use std::fs;
use std::path::Path;

// ── Constants ────────────────────────────────────────────────────────────────
const MAGIC: &[u8; 4] = b"JEZ1";
const HEADER_LEN: usize = 16;

// ── Types ────────────────────────────────────────────────────────────────────
pub(crate) type Windows = Vec<(usize, Vec<u8>)>;

// ── Functions ────────────────────────────────────────────────────────────────
pub(crate) fn write_frame(
    output: &Path,
    original_len: u64,
    chunks: &[(u32, Vec<u8>)],
) -> anyhow::Result<usize> {
    let total: usize = chunks.iter().map(|(_, stream)| stream.len()).sum();
    let mut frame = Vec::with_capacity(HEADER_LEN + chunks.len() * 8 + total);
    frame.extend_from_slice(MAGIC);
    frame.extend_from_slice(&u32::try_from(chunks.len())?.to_le_bytes());
    frame.extend_from_slice(&original_len.to_le_bytes());
    for (token_count, stream) in chunks {
        frame.extend_from_slice(&token_count.to_le_bytes());
        frame.extend_from_slice(&u32::try_from(stream.len())?.to_le_bytes());
    }
    for (_, stream) in chunks {
        frame.extend_from_slice(stream);
    }
    let frame_len = frame.len();
    fs::write(output, &frame)
        .map_err(|error| anyhow::anyhow!("failed to write {}: {error}", output.display()))?;
    Ok(frame_len)
}

pub(crate) fn read_frame(frame: &[u8]) -> anyhow::Result<(u64, Windows)> {
    if frame.len() < HEADER_LEN {
        anyhow::bail!("truncated header ({} bytes)", frame.len());
    }
    if frame[0..4] != *MAGIC {
        anyhow::bail!("bad magic (expected JEZ1)");
    }
    let num_windows = usize::try_from(read_u32(frame, 4)?)?;
    let original_len = read_u64(frame, 8)?;
    let mut cursor = HEADER_LEN;
    let mut table: Vec<(usize, usize)> = Vec::with_capacity(num_windows);
    for _ in 0..num_windows {
        let token_count = usize::try_from(read_u32(frame, cursor)?)?;
        let stream_len = usize::try_from(read_u32(frame, cursor + 4)?)?;
        table.push((token_count, stream_len));
        cursor += 8;
    }
    let mut windows: Windows = Vec::with_capacity(num_windows);
    for (token_count, stream_len) in table {
        if frame.len() - cursor < stream_len {
            anyhow::bail!("truncated stream");
        }
        windows.push((token_count, frame[cursor..cursor + stream_len].to_vec()));
        cursor += stream_len;
    }
    Ok((original_len, windows))
}

// ── Helpers ──────────────────────────────────────────────────────────────────
fn read_u32(frame: &[u8], at: usize) -> anyhow::Result<u32> {
    frame
        .get(at..at + 4)
        .and_then(|bytes| bytes.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| anyhow::anyhow!("truncated header"))
}

fn read_u64(frame: &[u8], at: usize) -> anyhow::Result<u64> {
    frame
        .get(at..at + 8)
        .and_then(|bytes| bytes.try_into().ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| anyhow::anyhow!("truncated header"))
}
