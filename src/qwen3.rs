use std::path::Path;

use burn::module::Module;
use burn::nn::EmbeddingConfig;
use burn::nn::Linear;
use burn::nn::LinearConfig;
use burn::nn::RmsNorm;
use burn::nn::RmsNormConfig;
use burn::prelude::*;
use burn::store::ModuleSnapshot;
use burn::store::PyTorchToBurnAdapter;
use burn::store::SafetensorsStore;
use burn::tensor::activation::silu;
use burn::tensor::activation::softmax;

// ── Types ────────────────────────────────────────────────────────────────────
#[derive(Debug, Clone)]
#[rustfmt::skip]
pub(crate) struct Qwen3Config {
    hidden_size:             usize,
    intermediate_size:       usize,
    num_hidden_layers:       usize,
    num_attention_heads:     usize,
    num_key_value_heads:     usize,
    head_dim:                usize,
    vocab_size:              usize,
    max_position_embeddings: usize,
    rms_norm_eps:            f64,
    rope_theta:              f64,
}

#[rustfmt::skip]
pub(crate) struct KvCache {
    keys:   Vec<Option<Tensor<4>>>,
    values: Vec<Option<Tensor<4>>>,
    lens:   Vec<usize>,
    window: usize,
    device: Device,
}

#[derive(Module, Debug)]
#[rustfmt::skip]
struct Qwen3Mlp {
    gate_proj: Linear,
    up_proj:   Linear,
    down_proj: Linear,
}

#[derive(Module, Debug)]
struct Qwen3Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    #[module(skip)]
    heads: usize,
    #[module(skip)]
    kv_heads: usize,
    #[module(skip)]
    head_dim: usize,
    #[module(skip)]
    rope_cos: Tensor<2>,
    #[module(skip)]
    rope_sin: Tensor<2>,
}

#[derive(Module, Debug)]
#[rustfmt::skip]
struct Qwen3DecoderLayer {
    input_layernorm:          RmsNorm,
    self_attn:                Qwen3Attention,
    post_attention_layernorm: RmsNorm,
    mlp:                      Qwen3Mlp,
}

#[derive(Module, Debug)]
pub(crate) struct Qwen3Model {
    embed_tokens: burn::nn::Embedding,
    layers: Vec<Qwen3DecoderLayer>,
    norm: RmsNorm,
    #[module(skip)]
    config: Qwen3Config,
}

// ── Impls ────────────────────────────────────────────────────────────────────
impl Qwen3Config {
    pub(crate) fn hardcoded() -> Self {
        Self {
            hidden_size: 640,
            intermediate_size: 1600,
            num_hidden_layers: 12,
            num_attention_heads: 10,
            num_key_value_heads: 10,
            head_dim: 64,
            vocab_size: 16384,
            max_position_embeddings: 512,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
        }
    }

    pub(crate) fn context_len(&self) -> usize {
        self.max_position_embeddings
    }
}

impl KvCache {
    pub(crate) fn new(window: usize, device: &Device) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            lens: Vec::new(),
            window,
            device: device.clone(),
        }
    }

    fn update(&mut self, layer: usize, key: Tensor<4>, value: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let [batch, heads, _, head_dim] = key.dims();
        while layer >= self.keys.len() {
            self.keys.push(None);
            self.values.push(None);
            self.lens.push(0);
        }
        let len = self.lens[layer];
        // K is stored transposed ([B, H, D, T]) so scores need no permute.
        let key_t = key.permute([0, 1, 3, 2]);
        let mut keys = match self.keys[layer].take() {
            Some(buffer) => buffer,
            None => Tensor::zeros([batch, heads, head_dim, self.window], &self.device),
        };
        keys = keys.slice_assign([0..batch, 0..heads, 0..head_dim, len..len + 1], key_t);
        let key_view = keys.clone().slice_dim(3, 0..len + 1);
        self.keys[layer] = Some(keys);
        let mut values = match self.values[layer].take() {
            Some(buffer) => buffer,
            None => Tensor::zeros([batch, heads, self.window, head_dim], &self.device),
        };
        values = values.slice_assign([0..batch, 0..heads, len..len + 1, 0..head_dim], value);
        let value_view = values.clone().slice_dim(2, 0..len + 1);
        self.values[layer] = Some(values);
        self.lens[layer] = len + 1;
        (key_view, value_view)
    }
}

impl Qwen3Mlp {
    fn new(config: &Qwen3Config, device: &Device) -> Self {
        Self {
            gate_proj: linear(config.hidden_size, config.intermediate_size, device),
            up_proj: linear(config.hidden_size, config.intermediate_size, device),
            down_proj: linear(config.intermediate_size, config.hidden_size, device),
        }
    }

    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let gate = silu(self.gate_proj.forward(input.clone()));
        let up = self.up_proj.forward(input);
        self.down_proj.forward(gate * up)
    }
}

impl Qwen3Attention {
    fn new(config: &Qwen3Config, device: &Device) -> Self {
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let (rope_cos, rope_sin) = rope_tables(
            config.max_position_embeddings,
            head_dim,
            config.rope_theta,
            device,
        );

        Self {
            q_proj: linear(config.hidden_size, heads * head_dim, device),
            k_proj: linear(config.hidden_size, kv_heads * head_dim, device),
            v_proj: linear(config.hidden_size, kv_heads * head_dim, device),
            o_proj: linear(heads * head_dim, config.hidden_size, device),
            q_norm: rms_norm(head_dim, config.rms_norm_eps, device),
            k_norm: rms_norm(head_dim, config.rms_norm_eps, device),
            heads,
            kv_heads,
            head_dim,
            rope_cos,
            rope_sin,
        }
    }

    fn forward(
        &self,
        input: Tensor<3>,
        start_pos: usize,
        layer: usize,
        cache: &mut KvCache,
    ) -> Tensor<3> {
        let [batch, seq, _] = input.dims();
        let heads = self.heads;
        let kv_heads = self.kv_heads;
        let head_dim = self.head_dim;

        let query = self
            .q_proj
            .forward(input.clone())
            .reshape([batch, seq, heads, head_dim])
            .permute([0, 2, 1, 3]);
        let query = self.q_norm.forward(query);

        let key = self
            .k_proj
            .forward(input.clone())
            .reshape([batch, seq, kv_heads, head_dim])
            .permute([0, 2, 1, 3]);
        let key = self.k_norm.forward(key);

        let value = self
            .v_proj
            .forward(input)
            .reshape([batch, seq, kv_heads, head_dim])
            .permute([0, 2, 1, 3]);

        let half = head_dim / 2;
        let cos = rope_slice(&self.rope_cos, start_pos, seq, half);
        let sin = rope_slice(&self.rope_sin, start_pos, seq, half);
        let query = apply_rope(query, cos.clone(), sin.clone());
        let key = apply_rope(key, cos, sin);

        let (key, value) = cache.update(layer, key, value);

        let scale = 1.0 / (head_dim as f32).sqrt();
        let scores = query.matmul(key) * scale;
        let weights = softmax(scores, 3);
        let attended = weights.matmul(value).permute([0, 2, 1, 3]);

        let joined = attended.reshape([batch, seq, heads * head_dim]);
        self.o_proj.forward(joined)
    }
}

impl Qwen3DecoderLayer {
    fn new(config: &Qwen3Config, device: &Device) -> Self {
        Self {
            input_layernorm: rms_norm(config.hidden_size, config.rms_norm_eps, device),
            self_attn: Qwen3Attention::new(config, device),
            post_attention_layernorm: rms_norm(config.hidden_size, config.rms_norm_eps, device),
            mlp: Qwen3Mlp::new(config, device),
        }
    }

    fn forward(
        &self,
        input: Tensor<3>,
        start_pos: usize,
        layer: usize,
        cache: &mut KvCache,
    ) -> Tensor<3> {
        let normalized = self.input_layernorm.forward(input.clone());
        let attended = self.self_attn.forward(normalized, start_pos, layer, cache);
        let summed = input + attended;
        let normalized = self.post_attention_layernorm.forward(summed.clone());
        let mlp = self.mlp.forward(normalized);
        summed + mlp
    }
}

impl Qwen3Model {
    fn new(config: Qwen3Config, device: &Device) -> Self {
        Self {
            embed_tokens: EmbeddingConfig::new(config.vocab_size, config.hidden_size).init(device),
            layers: (0..config.num_hidden_layers)
                .map(|_| Qwen3DecoderLayer::new(&config, device))
                .collect(),
            norm: rms_norm(config.hidden_size, config.rms_norm_eps, device),
            config,
        }
    }

    pub(crate) fn load(
        config: Qwen3Config,
        safetensors_path: impl AsRef<Path>,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let mut model = Self::new(config, device);
        let mut store = SafetensorsStore::from_file(safetensors_path.as_ref())
            .with_from_adapter(PyTorchToBurnAdapter)
            .with_key_remapping(r"^model\.", "")
            .allow_partial(true);
        let result = model
            .load_from(&mut store)
            .map_err(|error| anyhow::anyhow!("failed to load weights: {error}"))?;

        check_apply_result(&result, "safetensors file")?;
        Ok(model)
    }

    fn forward(
        &self,
        input_ids: Tensor<2, Int>,
        start_pos: usize,
        cache: &mut KvCache,
    ) -> Tensor<3> {
        let mut hidden = self.embed_tokens.forward(input_ids);
        for (layer, decoder) in self.layers.iter().enumerate() {
            hidden = decoder.forward(hidden, start_pos, layer, cache);
        }
        self.norm.forward(hidden)
    }

    pub(crate) fn lm_head(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, seq, hidden_size] = hidden.dims();
        let weight = self.embed_tokens.weight.val().transpose();
        hidden
            .reshape([batch * seq, hidden_size])
            .matmul(weight)
            .reshape([batch, seq, self.config.vocab_size])
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    pub(crate) fn next_logits_batch(
        &self,
        tokens: &[u32],
        start_pos: usize,
        cache: &mut KvCache,
        device: &Device,
    ) -> anyhow::Result<Vec<f32>> {
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&token| i32::try_from(token))
            .collect::<Result<Vec<i32>, _>>()?;
        let input_ids =
            Tensor::<2, Int>::from_data(TensorData::new(ids, [tokens.len(), 1]), device);
        let hidden = self.forward(input_ids, start_pos, cache);
        Ok(self.lm_head(hidden).into_data().try_to_vec::<f32>()?)
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────
fn linear(input: usize, output: usize, device: &Device) -> Linear {
    LinearConfig::new(input, output)
        .with_bias(false)
        .init(device)
}

fn rms_norm(dim: usize, eps: f64, device: &Device) -> RmsNorm {
    RmsNormConfig::new(dim).with_epsilon(eps).init(device)
}

fn check_apply_result(result: &burn::store::ApplyResult, source: &str) -> anyhow::Result<()> {
    if !result.errors.is_empty() {
        anyhow::bail!("weight shape/dtype errors: {:?}", result.errors);
    }
    if !result.missing.is_empty() {
        let missing: Vec<&str> = result
            .missing
            .iter()
            .map(|(path, _)| path.as_str())
            .collect();
        anyhow::bail!("missing tensors in {source}: {}", missing.join(", "));
    }
    if !result.unused.is_empty() {
        anyhow::bail!("unused tensors in {source}: {}", result.unused.join(", "));
    }
    Ok(())
}

fn rope_tables(
    max_positions: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
) -> (Tensor<2>, Tensor<2>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|pair| theta.powf(-2.0 * pair as f64 / head_dim as f64) as f32)
        .collect();

    let mut cos_values = Vec::with_capacity(max_positions * half);
    let mut sin_values = Vec::with_capacity(max_positions * half);
    for position in 0..max_positions {
        for &freq in &inv_freq {
            let angle = position as f32 * freq;
            cos_values.push(angle.cos());
            sin_values.push(angle.sin());
        }
    }

    let shape = [max_positions, half];
    (
        Tensor::<2>::from_data(TensorData::new(cos_values, shape), device),
        Tensor::<2>::from_data(TensorData::new(sin_values, shape), device),
    )
}

fn rope_slice(table: &Tensor<2>, start_pos: usize, seq: usize, half: usize) -> Tensor<4> {
    table
        .clone()
        .slice_dim(0, start_pos..start_pos + seq)
        .reshape([1, 1, seq, half])
}

fn apply_rope(x: Tensor<4>, cos: Tensor<4>, sin: Tensor<4>) -> Tensor<4> {
    let half = x.dims()[3] / 2;
    let x1 = x.clone().slice_dim(3, 0..half);
    let x2 = x.slice_dim(3, half..half * 2);
    let left = x1.clone() * cos.clone() - x2.clone() * sin.clone();
    let right = x2 * cos + x1 * sin;
    Tensor::cat(vec![left, right], 3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(device: &Device, values: [f32; 2]) -> Tensor<4> {
        Tensor::<4>::from_data(TensorData::new(values.to_vec(), [1, 1, 1, 2]), device)
    }

    fn values(tensor: Tensor<4>) -> Vec<f32> {
        let Ok(data) = tensor.into_data().try_to_vec::<f32>() else {
            panic!("tensor data conversion should succeed");
        };
        data
    }

    #[test]
    fn cache_update_returns_written_history() {
        let device = Device::default();
        let mut cache = KvCache::new(4, &device);
        let (key, value) =
            cache.update(0, tensor(&device, [1.0, 2.0]), tensor(&device, [3.0, 4.0]));
        assert_eq!(key.dims(), [1, 1, 2, 1]);
        assert_eq!(value.dims(), [1, 1, 1, 2]);
        let (key, value) =
            cache.update(0, tensor(&device, [5.0, 6.0]), tensor(&device, [7.0, 8.0]));
        assert_eq!(key.dims(), [1, 1, 2, 2]);
        assert_eq!(value.dims(), [1, 1, 2, 2]);
        assert_eq!(values(key), vec![1.0, 5.0, 2.0, 6.0]);
        assert_eq!(values(value), vec![3.0, 4.0, 7.0, 8.0]);
    }

    #[test]
    fn cache_positions_are_per_layer() {
        let device = Device::default();
        let mut cache = KvCache::new(4, &device);
        let _ = cache.update(1, tensor(&device, [1.0, 2.0]), tensor(&device, [3.0, 4.0]));
        let _ = cache.update(
            0,
            tensor(&device, [10.0, 20.0]),
            tensor(&device, [30.0, 40.0]),
        );
        let (key, value) =
            cache.update(0, tensor(&device, [5.0, 6.0]), tensor(&device, [7.0, 8.0]));
        assert_eq!(key.dims(), [1, 1, 2, 2]);
        assert_eq!(values(key), vec![10.0, 5.0, 20.0, 6.0]);
        assert_eq!(values(value), vec![30.0, 40.0, 7.0, 8.0]);
    }
}
