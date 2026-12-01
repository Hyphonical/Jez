// ── Constants ────────────────────────────────────────────────────────────────
pub(crate) const CDF_TOTAL: u32 = 1 << 24;
const MIN_PROB: u32 = 1;

// ── Functions ────────────────────────────────────────────────────────────────
pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut weights: Vec<f32> = logits.iter().map(|&logit| (logit - peak).exp()).collect();
    let total: f32 = weights.iter().sum();
    if total > 0.0 {
        for weight in &mut weights {
            *weight /= total;
        }
    }
    weights
}

pub(crate) fn probs_to_cdf(probs: &[f32], total: u32) -> anyhow::Result<Vec<u32>> {
    let symbols = probs.len();
    let scale = total - u32::try_from(symbols)? * MIN_PROB;
    let mut counts: Vec<u32> = probs
        .iter()
        .map(|&prob| (prob * scale as f32) as u32)
        .map(|count| count.max(MIN_PROB))
        .collect();

    let current: u32 = counts.iter().sum();
    if current != total {
        let mut peak = 0;
        for id in 1..counts.len() {
            if counts[id] > counts[peak] {
                peak = id;
            }
        }
        counts[peak] = counts[peak].wrapping_add(total.wrapping_sub(current));
    }

    let mut cdf = Vec::with_capacity(symbols + 1);
    cdf.push(0);
    let mut running: u32 = 0;
    for count in &counts {
        running += count;
        cdf.push(running);
    }
    Ok(cdf)
}
