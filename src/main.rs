mod batch;
mod cdf;
mod cli;
mod coder;
mod frame;
mod palette;
mod progress;
mod qwen3;
mod term;
mod tokenizer;

use std::fs;
use std::io;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use burn::prelude::*;

use batch::Batch;
use cli::Action;
use cli::Config;
use cli::Mode;
use frame::read_frame;
use frame::write_frame;
use progress::Progress;
use qwen3::Qwen3Config;
use qwen3::Qwen3Model;
use term::ColorChoice;
use term::Term;
use tokenizer::Tokenizer;

// ── Functions ────────────────────────────────────────────────────────────────
fn main() {
    std::process::exit(real_main());
}

fn real_main() -> i32 {
    let config = match cli::parse() {
        Action::Run(c) => c,
        Action::Exit(code) => return code,
    };
    run(&config)
}

// ── Helpers ──────────────────────────────────────────────────────────────────
fn run(config: &Config) -> i32 {
    let choice = if config.no_color {
        ColorChoice::Never
    } else {
        ColorChoice::Auto
    };
    let term = Term::stderr(choice);
    let device = Device::default();
    let verb = match config.mode {
        Mode::Compress => "compress",
        Mode::Decompress => "decompress",
    };
    let mut stderr = io::stderr().lock();
    if term.is_tty() {
        print_summary(&term, &mut stderr, config, verb);
    } else {
        term.row(
            &mut stderr,
            verb,
            &config.input.display().to_string(),
            palette::CYAN,
        );
    }
    let result = match config.mode {
        Mode::Compress => compress_file(config, &term, &mut stderr, &device),
        Mode::Decompress => decompress_file(config, &term, &mut stderr, &device),
    };
    match result {
        Ok(()) => 0,
        Err(err) => {
            term.error(
                &mut stderr,
                &format!("{verb} failed"),
                Some(&format!("{err:#}")),
                Some("pass --model-dir <path>"),
            );
            1
        }
    }
}

fn open_model(config: &Config, device: &Device) -> anyhow::Result<(Qwen3Model, Tokenizer, usize)> {
    let dir = config
        .model_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("model"));
    let weights = find_weights(&dir)?;
    let tokenizer = Tokenizer::load(dir.join("tokenizer.json"))?;
    let model_config = Qwen3Config::hardcoded();
    let window = model_config.context_len();
    let model = Qwen3Model::load(model_config, weights, device)?;
    Ok((model, tokenizer, window))
}

fn find_weights(dir: &Path) -> anyhow::Result<PathBuf> {
    for name in ["Supra-2.5-Pro-Base.safetensors", "model.safetensors"] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    anyhow::bail!(
        "no weights in {} (expected Supra-2.5-Pro-Base.safetensors or model.safetensors)",
        dir.display()
    )
}

fn compress_file(
    config: &Config,
    term: &Term,
    stderr: &mut io::StderrLock<'_>,
    device: &Device,
) -> anyhow::Result<()> {
    let started = Instant::now();
    let (model, tokenizer, window) = open_model(config, device)?;
    let text = fs::read_to_string(&config.input)
        .map_err(|error| anyhow::anyhow!("failed to read {}: {error}", config.input.display()))?;
    let ids = tokenizer.encode(&text)?;
    let mut progress = Progress::new(term, stderr, "compressing", ids.len());
    let mut chunks: Vec<(u32, Vec<u8>)> = Vec::new();
    let parts: Vec<&[u32]> = ids.chunks(window).collect();
    {
        let mut batch = Batch::new(&model, device, &mut progress);
        for group in parts.chunks(batch::LANES) {
            chunks.extend(batch.encode_group(group)?);
        }
    }
    progress.finish();
    drop(progress);
    let frame_len = write_frame(&config.output, u64::try_from(text.len())?, &chunks)?;
    let ratio = if text.is_empty() {
        0.0
    } else {
        frame_len as f64 / text.len() as f64
    };
    let percent = ratio * 100.0;
    let seconds = started.elapsed().as_secs_f64();
    term.row(
        stderr,
        "ratio",
        &format!("{ratio:.3} ({percent:.1}%)"),
        palette::FOREGROUND,
    );
    term.row(
        stderr,
        "time",
        &format!("{seconds:.1} s"),
        palette::FOREGROUND,
    );
    term.row(stderr, "compress", "✓ done", palette::GREEN);
    Ok(())
}

fn decompress_file(
    config: &Config,
    term: &Term,
    stderr: &mut io::StderrLock<'_>,
    device: &Device,
) -> anyhow::Result<()> {
    let started = Instant::now();
    let (model, tokenizer, _window) = open_model(config, device)?;
    let frame = fs::read(&config.input)
        .map_err(|error| anyhow::anyhow!("failed to read {}: {error}", config.input.display()))?;
    let (original_len, mut windows) = read_frame(&frame)?;
    let total: usize = windows.iter().map(|(count, _)| *count).sum();
    let mut progress = Progress::new(term, stderr, "decompressing", total);
    let mut ids: Vec<u32> = Vec::new();
    {
        let mut batch = Batch::new(&model, device, &mut progress);
        while !windows.is_empty() {
            let take = batch::LANES.min(windows.len());
            let group: Vec<(usize, Vec<u8>)> = windows.drain(..take).collect();
            ids.extend(batch.decode_group(group)?);
        }
    }
    progress.finish();
    drop(progress);
    let text = tokenizer.decode(&ids)?;
    if u64::try_from(text.len()).unwrap_or(u64::MAX) != original_len {
        anyhow::bail!("decoded {} bytes, header says {original_len}", text.len());
    }
    fs::write(&config.output, &text)
        .map_err(|error| anyhow::anyhow!("failed to write {}: {error}", config.output.display()))?;
    let seconds = started.elapsed().as_secs_f64();
    term.row(
        stderr,
        "time",
        &format!("{seconds:.1} s"),
        palette::FOREGROUND,
    );
    term.row(stderr, "decompress", "✓ done", palette::GREEN);
    Ok(())
}

fn print_summary(term: &Term, stderr: &mut io::StderrLock<'_>, config: &Config, verb: &str) {
    term.rule(stderr, "Jez");
    term.row(stderr, "action", verb, palette::FOREGROUND);
    term.row(
        stderr,
        "input",
        &config.input.display().to_string(),
        palette::CYAN,
    );
    term.row(
        stderr,
        "output",
        &config.output.display().to_string(),
        palette::CYAN,
    );
    if let Some(dir) = &config.model_dir {
        term.row(stderr, "model", &dir.display().to_string(), palette::CYAN);
    }
}
