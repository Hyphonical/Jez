use std::path::Path;

use tokenizers::Tokenizer as HfTokenizer;

// ── Types ────────────────────────────────────────────────────────────────────
pub(crate) struct Tokenizer {
    inner: HfTokenizer,
}

// ── Impls ────────────────────────────────────────────────────────────────────
impl Tokenizer {
    pub(crate) fn load(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let inner = HfTokenizer::from_file(path)
            .map_err(|error| anyhow::anyhow!("failed to load tokenizer: {error}"))?;
        Ok(Self { inner })
    }

    pub(crate) fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|error| anyhow::anyhow!("failed to encode text: {error}"))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub(crate) fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        self.inner
            .decode(ids, true)
            .map_err(|error| anyhow::anyhow!("failed to decode token ids: {error}"))
    }
}
