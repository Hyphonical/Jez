//! Model download and on-disk model resolution.

use std::fs;
use std::io;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use crate::cli::DownloadConfig;
use crate::palette;
use crate::progress::Progress;
use crate::term::Term;

// ── Constants ────────────────────────────────────────────────────────────────
const MODEL_URL: &str =
    "https://huggingface.co/SupraLabs/Supra2.5-Pro-Base/resolve/main/model.safetensors";
const TOKENIZER_URL: &str =
    "https://huggingface.co/SupraLabs/Supra2.5-Pro-Base/resolve/main/tokenizer.json";
const MODEL_FILE: &str = "model.safetensors";
const TOKENIZER_FILE: &str = "tokenizer.json";
const WEIGHT_NAMES: [&str; 2] = ["Supra-2.5-Pro-Base.safetensors", "model.safetensors"];
const CHUNK: usize = 64 * 1024;

// ── Functions ────────────────────────────────────────────────────────────────
pub(crate) fn run(
    config: &DownloadConfig,
    term: &Term,
    stderr: &mut io::StderrLock<'_>,
) -> anyhow::Result<()> {
    let dir = download_dir(config.model_dir.as_deref())?;
    fs::create_dir_all(&dir)
        .map_err(|error| anyhow::anyhow!("failed to create {}: {error}", dir.display()))?;
    let weights = dir.join(MODEL_FILE);
    let tokenizer = dir.join(TOKENIZER_FILE);
    let started = Instant::now();
    fetch(MODEL_URL, &weights, "model", term, stderr, config.force)?;
    fetch(
        TOKENIZER_URL,
        &tokenizer,
        "tokenizer.json",
        term,
        stderr,
        config.force,
    )?;
    term.row(
        stderr,
        "weights",
        &weights.display().to_string(),
        palette::CYAN,
    );
    term.row(
        stderr,
        "tokenizer",
        &tokenizer.display().to_string(),
        palette::CYAN,
    );
    term.row(stderr, "download", "✓ done", palette::GREEN);
    let seconds = started.elapsed().as_secs_f64();
    term.row(
        stderr,
        "time",
        &format!("{seconds:.1} s"),
        palette::FOREGROUND,
    );
    Ok(())
}

/// Resolve weights + tokenizer from the candidate list.
///
/// An explicit `--model-dir` is honoured strictly (no silent fallback);
/// otherwise we search `~/.jez`, the directory next to the executable,
/// and `./model` in that order.
pub(crate) fn resolve_model_files(explicit: Option<&Path>) -> anyhow::Result<(PathBuf, PathBuf)> {
    let candidates = candidate_dirs(explicit);
    let weights = candidates
        .iter()
        .find_map(|dir| find_weights_in(dir))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no model weights found (searched: {}); run `jez download`",
                join_dirs(&candidates)
            )
        })?;
    let tokenizer = weights
        .parent()
        .map(|parent| parent.join(TOKENIZER_FILE))
        .filter(|path| path.is_file())
        .or_else(|| {
            candidates
                .iter()
                .map(|dir| dir.join(TOKENIZER_FILE))
                .find(|path| path.is_file())
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no tokenizer.json found (searched: {}); run `jez download`",
                join_dirs(&candidates)
            )
        })?;
    Ok((weights, tokenizer))
}

// ── Helpers ──────────────────────────────────────────────────────────────────
fn download_dir(explicit: Option<&Path>) -> anyhow::Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir.to_path_buf());
    }
    default_model_dir()
        .ok_or_else(|| anyhow::anyhow!("no home directory found; pass --model-dir <path>"))
}

fn default_model_dir() -> Option<PathBuf> {
    home_dir().map(|home| home.join(".jez"))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()))
        .map(PathBuf::from)
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
}

fn candidate_dirs(explicit: Option<&Path>) -> Vec<PathBuf> {
    if let Some(dir) = explicit {
        return vec![dir.to_path_buf()];
    }
    let mut dirs = Vec::new();
    if let Some(dir) = default_model_dir() {
        dirs.push(dir);
    }
    if let Some(dir) = exe_dir() {
        dirs.push(dir);
    }
    dirs.push(PathBuf::from("model"));
    dirs
}

fn find_weights_in(dir: &Path) -> Option<PathBuf> {
    WEIGHT_NAMES
        .iter()
        .map(|name| dir.join(name))
        .find(|candidate| candidate.is_file())
}

fn join_dirs(dirs: &[PathBuf]) -> String {
    dirs.iter()
        .map(|dir| dir.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn fetch(
    url: &str,
    dest: &Path,
    label: &str,
    term: &Term,
    stderr: &mut io::StderrLock<'_>,
    force: bool,
) -> anyhow::Result<()> {
    if dest.is_file() && !force {
        term.row(stderr, "found", &dest.display().to_string(), palette::CYAN);
        return Ok(());
    }
    let mut response = ureq::get(url)
        .call()
        .map_err(|error| anyhow::anyhow!("failed to reach {url}: {error}"))?;
    let total = response
        .headers()
        .get("content-length")
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.parse::<usize>().ok())
        .unwrap_or(0);
    let mut part = dest.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    download_body(&mut response, &part, label, term, stderr, total)?;
    fs::rename(&part, dest)
        .map_err(|error| anyhow::anyhow!("failed to save {}: {error}", dest.display()))?;
    Ok(())
}

fn download_body(
    response: &mut ureq::http::Response<ureq::Body>,
    part: &Path,
    label: &str,
    term: &Term,
    stderr: &mut io::StderrLock<'_>,
    total: usize,
) -> anyhow::Result<()> {
    let mut file = fs::File::create(part)
        .map_err(|error| anyhow::anyhow!("failed to write {}: {error}", part.display()))?;
    let mut progress = Progress::new_bytes(term, stderr, label, total);
    let mut written = 0usize;
    let mut buffer = vec![0u8; CHUNK];
    let result = (|| -> anyhow::Result<usize> {
        loop {
            let n = response
                .body_mut()
                .as_reader()
                .read(&mut buffer)
                .map_err(|error| anyhow::anyhow!("download interrupted: {error}"))?;
            if n == 0 {
                break;
            }
            // Ignoring the write error here would silently corrupt the weights;
            // propagate it and drop the partial file instead.
            file.write_all(&buffer[..n])
                .map_err(|error| anyhow::anyhow!("failed to write {}: {error}", part.display()))?;
            written += n;
            progress.update(written);
        }
        Ok(written)
    })();
    match result {
        Ok(bytes) if total > 0 && bytes != total => {
            let _ = fs::remove_file(part);
            anyhow::bail!("download truncated ({bytes} of {total} bytes)");
        }
        Ok(_) => {
            progress.finish();
            drop(progress);
            Ok(())
        }
        Err(error) => {
            let _ = fs::remove_file(part);
            Err(error)
        }
    }
}
