//! Help output is best-effort: ignored writes must not fail parsing.

use std::io;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;

use crate::palette::CYAN;
use crate::palette::FOREGROUND;
use crate::term::ColorChoice;
use crate::term::Term;
use crate::term::WIDTH;
use crate::term::pad;
use crate::term::wrap;

// ── Constants ────────────────────────────────────────────────────────────────
#[rustfmt::skip]
const VERSION_LINE: &str = "Jez";
#[rustfmt::skip]
const COMPRESS:     &str = "compress";
#[rustfmt::skip]
const DECOMPRESS:   &str = "decompress";
#[rustfmt::skip]
const DOWNLOAD:     &str = "download";
#[rustfmt::skip]
const ROWS: &[(&str, &str, &str, &str)] = &[
    ("<input>",      "",    "File to compress or decompress",                     "path"),
    ("[output]",     "",    "Output path (defaults next to input)",               "path"),
    ("--model-dir",  "",    "Directory with model weights and tokenizer",         "path"),
    ("--lanes",      "",    "Batch lanes for compress/decompress (must match decode)", "n"),
    ("--force",      "",    "Re-download model files even if present (download only)", "bool"),
    ("--no-color",   "",    "Plain output without color",                        "bool"),
    ("--help",       "-h",  "Show help",                                        "bool"),
    ("--version",    "-V",  "Show the version",                                  "bool"),
];

// ── Types ────────────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Compress,
    Decompress,
}

#[rustfmt::skip]
pub(crate) struct Config {
    pub(crate) mode:      Mode,
    pub(crate) input:     PathBuf,
    pub(crate) output:    PathBuf,
    pub(crate) no_color:  bool,
    pub(crate) model_dir: Option<PathBuf>,
    pub(crate) lanes:     usize,
}

#[rustfmt::skip]
pub(crate) struct DownloadConfig {
    pub(crate) model_dir: Option<PathBuf>,
    pub(crate) no_color:  bool,
    pub(crate) force:     bool,
}

pub(crate) enum Action {
    Run(Config),
    Download(DownloadConfig),
    Exit(i32),
}

enum InfoRequest {
    None,
    Help,
    Version,
}

struct TailOptions {
    color: ColorChoice,
    info: InfoRequest,
    model_dir: Option<PathBuf>,
    lanes: usize,
}

struct ParseError {
    title: String,
    detail: String,
}

#[rustfmt::skip]
struct FlagRow {
    flag:    &'static str,
    alias:   &'static str,
    desc:    &'static str,
    kind:    &'static str,
}

// ── Functions ────────────────────────────────────────────────────────────────
pub(crate) fn parse() -> Action {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let color = if args.iter().any(|arg| arg == "--no-color") {
        ColorChoice::Never
    } else {
        ColorChoice::Auto
    };
    match parse_args(&args) {
        Ok(action) => action,
        Err(err) => fail_arg(color, &err.title, &err.detail, Some("see jez --help")),
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────
fn flags() -> Vec<FlagRow> {
    ROWS.iter()
        .map(|&(flag, alias, desc, kind)| FlagRow {
            flag,
            alias,
            desc,
            kind,
        })
        .collect()
}

fn parse_args(raw: &[String]) -> Result<Action, ParseError> {
    let mut iter = raw.iter();
    let Some(first) = iter.next() else {
        return Err(ParseError {
            title: "missing command".to_string(),
            detail: "expected 'compress', 'decompress' or 'download'".to_string(),
        });
    };
    match first.as_str() {
        "-h" | "--help" => {
            print_help(ColorChoice::Auto);
            return Ok(Action::Exit(0));
        }
        "-V" | "--version" => {
            println!("{VERSION_LINE} {}", env!("CARGO_PKG_VERSION"));
            return Ok(Action::Exit(0));
        }
        _ => {}
    }
    let tail: Vec<String> = iter.cloned().collect();
    if first == DOWNLOAD {
        return parse_download_tail(&tail);
    }
    let mode = parse_mode(first)?;
    parse_tail(mode, &tail)
}

fn parse_mode(raw: &str) -> Result<Mode, ParseError> {
    match raw {
        COMPRESS => Ok(Mode::Compress),
        DECOMPRESS => Ok(Mode::Decompress),
        other => Err(ParseError {
            title: format!("unexpected argument '{other}'"),
            detail: "expected 'compress', 'decompress' or 'download'".to_string(),
        }),
    }
}

fn parse_tail(mode: Mode, raw: &[String]) -> Result<Action, ParseError> {
    let mut color = ColorChoice::Auto;
    let mut model_dir: Option<PathBuf> = None;
    let mut lanes = crate::batch::LANES;
    let mut positionals: Vec<PathBuf> = Vec::new();
    let mut iter = raw.iter().peekable();
    let mut info = InfoRequest::None;
    while let Some(arg) = iter.next() {
        let (flag, inline) = split_flag(arg);
        match flag {
            "-h" | "--help" if inline.is_none() => info = InfoRequest::Help,
            "-V" | "--version" if inline.is_none() => {
                if !matches!(info, InfoRequest::Help) {
                    info = InfoRequest::Version;
                }
            }
            "--no-color" if inline.is_none() => color = ColorChoice::Never,
            "--model-dir" => {
                let val = next_value(flag, inline, &mut iter, "expected a path")?;
                model_dir = Some(PathBuf::from(val));
            }
            "--lanes" => {
                let val = next_value(flag, inline, &mut iter, "expected a number")?;
                lanes = parse_lanes(val)?;
            }
            other if other.starts_with('-') => return Err(unknown_option(arg)),
            _ => positionals.push(PathBuf::from(arg)),
        }
    }
    let options = TailOptions {
        color,
        info,
        model_dir,
        lanes,
    };
    finish_action(mode, &positionals, options)
}

fn parse_download_tail(raw: &[String]) -> Result<Action, ParseError> {
    let mut color = ColorChoice::Auto;
    let mut model_dir: Option<PathBuf> = None;
    let mut force = false;
    let mut info = InfoRequest::None;
    let mut iter = raw.iter().peekable();
    while let Some(arg) = iter.next() {
        let (flag, inline) = split_flag(arg);
        match flag {
            "-h" | "--help" if inline.is_none() => info = InfoRequest::Help,
            "-V" | "--version" if inline.is_none() => {
                if !matches!(info, InfoRequest::Help) {
                    info = InfoRequest::Version;
                }
            }
            "--no-color" if inline.is_none() => color = ColorChoice::Never,
            "--model-dir" => {
                let val = next_value(flag, inline, &mut iter, "expected a path")?;
                model_dir = Some(PathBuf::from(val));
            }
            "--force" if inline.is_none() => force = true,
            other if other.starts_with('-') => return Err(unknown_option(arg)),
            _ => {
                return Err(ParseError {
                    title: format!("unexpected argument '{arg}'"),
                    detail: "download takes no file arguments".to_string(),
                });
            }
        }
    }
    if let Some(action) = info_action(&info, color) {
        return Ok(action);
    }
    Ok(Action::Download(DownloadConfig {
        model_dir,
        no_color: matches!(color, ColorChoice::Never),
        force,
    }))
}

fn parse_lanes(raw: &str) -> Result<usize, ParseError> {
    raw.parse::<usize>()
        .ok()
        .filter(|lanes| *lanes >= 1)
        .ok_or_else(|| ParseError {
            title: format!("invalid lanes '{raw}'"),
            detail: "expected a positive integer".to_string(),
        })
}

fn unknown_option(arg: &str) -> ParseError {
    ParseError {
        title: format!("unexpected argument '{arg}'"),
        detail: "unknown option".to_string(),
    }
}

fn info_action(info: &InfoRequest, color: ColorChoice) -> Option<Action> {
    match info {
        InfoRequest::Help => {
            print_help(color);
            Some(Action::Exit(0))
        }
        InfoRequest::Version => {
            println!("{VERSION_LINE} {}", env!("CARGO_PKG_VERSION"));
            Some(Action::Exit(0))
        }
        InfoRequest::None => None,
    }
}

fn finish_action(
    mode: Mode,
    positionals: &[PathBuf],
    options: TailOptions,
) -> Result<Action, ParseError> {
    if let Some(action) = info_action(&options.info, options.color) {
        return Ok(action);
    }
    let Some(input) = positionals.first().cloned() else {
        return Err(ParseError {
            title: "missing input".to_string(),
            detail: "expected a file path".to_string(),
        });
    };
    if positionals.len() > 2 {
        return Err(ParseError {
            title: format!("unexpected argument '{}'", positionals[2].display()),
            detail: "expected at most input and output".to_string(),
        });
    }
    let output = positionals
        .get(1)
        .cloned()
        .unwrap_or_else(|| default_output(&input, mode));
    let no_color = matches!(options.color, ColorChoice::Never);
    Ok(Action::Run(Config {
        mode,
        input,
        output,
        no_color,
        model_dir: options.model_dir,
        lanes: options.lanes,
    }))
}

fn default_output(input: &Path, mode: Mode) -> PathBuf {
    match mode {
        Mode::Compress => {
            let mut owned = input.as_os_str().to_owned();
            owned.push(".jez");
            PathBuf::from(owned)
        }
        Mode::Decompress => {
            if let Some(parent) = input.parent() {
                let name = input
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("output.bin");
                let stripped = name.strip_suffix(".jez").unwrap_or(name);
                parent.join(stripped)
            } else {
                input.with_extension("")
            }
        }
    }
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((name, value)) => (name, Some(value)),
        None => (arg, None),
    }
}

fn next_value<'a>(
    flag: &str,
    inline: Option<&'a str>,
    args: &mut std::iter::Peekable<std::slice::Iter<'a, String>>,
    expected: &str,
) -> Result<&'a str, ParseError> {
    if let Some(val) = inline {
        if val.is_empty() {
            return Err(ParseError {
                title: format!("missing value for '{flag}'"),
                detail: expected.to_string(),
            });
        }
        return Ok(val);
    }
    args.next().map(String::as_str).ok_or_else(|| ParseError {
        title: format!("missing value for '{flag}'"),
        detail: expected.to_string(),
    })
}

fn fail_arg(color: ColorChoice, title: &str, detail: &str, hint: Option<&str>) -> Action {
    let term = Term::stderr(color);
    let mut err = io::stderr().lock();
    term.error(&mut err, title, Some(detail), hint);
    Action::Exit(2)
}

fn print_help(color: ColorChoice) {
    let term = Term::stdout(color);
    let mut out = io::stdout().lock();
    let header = format!("{VERSION_LINE} (v{})", env!("CARGO_PKG_VERSION"));
    term.rule(&mut out, &header);
    for line in wrap(env!("CARGO_PKG_DESCRIPTION"), WIDTH - 2) {
        let _ = writeln!(out, "  {}", term.paint(&line, CYAN));
    }
    term.group(&mut out, "Usage");
    let _ = writeln!(
        out,
        "    {}",
        term.paint(
            "jez <compress|decompress> [options] <input> [output]",
            FOREGROUND
        )
    );
    let _ = writeln!(
        out,
        "    {}",
        term.paint("jez download [options]", FOREGROUND)
    );
    term.group(&mut out, "Options");
    print_flag_rows(&term, &mut out);
    term.group(&mut out, "Examples");
    print_examples(&term, &mut out);
}

fn print_flag_rows(term: &Term, out: &mut io::StdoutLock<'static>) {
    let flags = flags();
    let w_flag = flags.iter().map(|r| r.flag.len()).max().unwrap_or(0) + 2;
    let w_alias = flags.iter().map(|r| r.alias.len()).max().unwrap_or(0) + 2;
    let w_desc = flags.iter().map(|r| r.desc.len()).max().unwrap_or(0) + 2;
    let w_kind = flags.iter().map(|r| r.kind.len()).max().unwrap_or(0) + 2;
    for r in &flags {
        let left = format!("    {}{}", pad(r.flag, w_flag), pad(r.alias, w_alias));
        let right = format!("{}{}", pad(r.desc, w_desc), pad(r.kind, w_kind));
        let _ = writeln!(
            out,
            "{}{}",
            term.paint(&left, FOREGROUND),
            term.paint(&right, CYAN)
        );
    }
}

fn print_examples(term: &Term, out: &mut io::StdoutLock<'static>) {
    let examples = examples();
    let w_cmd = examples.iter().map(|(c, _)| c.len()).max().unwrap_or(0) + 2;
    for (cmd, desc) in &examples {
        let left = pad(&format!("    {cmd}"), w_cmd + 4);
        let _ = writeln!(
            out,
            "{}{}",
            term.paint(&left, FOREGROUND),
            term.paint(desc, CYAN)
        );
    }
}

fn examples() -> Vec<(&'static str, &'static str)> {
    vec![
        ("jez download", "fetch model weights to ~/.jez"),
        ("jez compress notes.txt", "notes.txt.jez next to the input"),
        ("jez decompress notes.txt.jez", "restores notes.txt"),
        ("jez compress big.log out.jez", "explicit output path"),
    ]
}
