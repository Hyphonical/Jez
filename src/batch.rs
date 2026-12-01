use burn::prelude::Device;

use crate::cdf::CDF_TOTAL;
use crate::cdf::probs_to_cdf;
use crate::cdf::softmax;
use crate::coder::ArithmeticDecoder;
use crate::coder::ArithmeticEncoder;
use crate::progress::Progress;
use crate::qwen3::KvCache;
use crate::qwen3::Qwen3Model;

// ── Constants ────────────────────────────────────────────────────────────────
// Encode and decode must use the same value: batch shape changes the logits.
pub(crate) const LANES: usize = 32;
const START_TOKEN: u32 = 0;

// ── Types ────────────────────────────────────────────────────────────────────
#[rustfmt::skip]
pub(crate) struct Batch<'m, 'p, 't> {
    model:    &'m Qwen3Model,
    device:   &'m Device,
    progress: &'p mut Progress<'t>,
    done:     usize,
}

// ── Impls ────────────────────────────────────────────────────────────────────
impl<'m, 'p, 't> Batch<'m, 'p, 't> {
    pub(crate) fn new(
        model: &'m Qwen3Model,
        device: &'m Device,
        progress: &'p mut Progress<'t>,
    ) -> Self {
        Self {
            model,
            device,
            progress,
            done: 0,
        }
    }

    pub(crate) fn encode_group(&mut self, parts: &[&[u32]]) -> anyhow::Result<Vec<(u32, Vec<u8>)>> {
        let steps = parts.iter().map(|part| part.len()).max().unwrap_or(0);
        let mut cache = KvCache::new(steps.max(1), self.device);
        let mut encoders: Vec<ArithmeticEncoder> =
            parts.iter().map(|_| ArithmeticEncoder::new()).collect();
        let mut previous = vec![START_TOKEN; parts.len()];
        for position in 0..steps {
            let logits =
                self.model
                    .next_logits_batch(&previous, position, &mut cache, self.device)?;
            let vocab = self.model.vocab_size();
            for (lane, part) in parts.iter().enumerate() {
                let Some(&token) = part.get(position) else {
                    continue;
                };
                let row = &logits[lane * vocab..(lane + 1) * vocab];
                let table = probs_to_cdf(&softmax(row), CDF_TOTAL)?;
                encoders[lane].encode_symbol(&table, usize::try_from(token)?);
                previous[lane] = token;
                self.done += 1;
                self.progress.update(self.done);
            }
        }
        let mut chunks = Vec::with_capacity(encoders.len());
        for (part, encoder) in parts.iter().zip(encoders) {
            chunks.push((u32::try_from(part.len())?, encoder.finish()));
        }
        Ok(chunks)
    }

    pub(crate) fn decode_group(
        &mut self,
        windows: Vec<(usize, Vec<u8>)>,
    ) -> anyhow::Result<Vec<u32>> {
        let counts: Vec<usize> = windows.iter().map(|(count, _)| *count).collect();
        let mut decoders: Vec<ArithmeticDecoder> = windows
            .into_iter()
            .map(|(_, stream)| ArithmeticDecoder::new(stream))
            .collect();
        let mut parts: Vec<Vec<u32>> = counts
            .iter()
            .map(|&count| Vec::with_capacity(count))
            .collect();
        let mut previous = vec![START_TOKEN; decoders.len()];
        let steps = counts.iter().copied().max().unwrap_or(0);
        let mut cache = KvCache::new(steps.max(1), self.device);
        for position in 0..steps {
            let logits =
                self.model
                    .next_logits_batch(&previous, position, &mut cache, self.device)?;
            let vocab = self.model.vocab_size();
            for lane in 0..decoders.len() {
                if position >= counts[lane] {
                    continue;
                }
                let row = &logits[lane * vocab..(lane + 1) * vocab];
                let table = probs_to_cdf(&softmax(row), CDF_TOTAL)?;
                let token = u32::try_from(decoders[lane].decode_symbol(&table))?;
                parts[lane].push(token);
                previous[lane] = token;
                self.done += 1;
                self.progress.update(self.done);
            }
        }
        Ok(parts.into_iter().flatten().collect())
    }
}
