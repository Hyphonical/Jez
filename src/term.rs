//! Terminal output is best-effort: ignored writes must not abort compression.

use std::io;
use std::io::IsTerminal;
use std::io::Write;

use crate::palette::BLUE;
use crate::palette::CYAN;
use crate::palette::FOREGROUND;
use crate::palette::RED;
use crate::palette::Rgb;

// ── Constants ────────────────────────────────────────────────────────────────
pub(crate) const WIDTH: usize = 96;
const H: char = '\u{2501}';
const CROSS: char = '\u{2715}';

// ── Types ────────────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColorChoice {
    Auto,
    Never,
}

pub(crate) struct Term {
    tty: bool,
    color: bool,
}

// ── Impls ────────────────────────────────────────────────────────────────────
impl Term {
    pub(crate) fn stderr(choice: ColorChoice) -> Self {
        Self::for_stream(io::stderr().is_terminal(), choice)
    }

    pub(crate) fn stdout(choice: ColorChoice) -> Self {
        Self::for_stream(io::stdout().is_terminal(), choice)
    }

    fn for_stream(tty: bool, choice: ColorChoice) -> Self {
        Self {
            tty,
            color: tty && matches!(choice, ColorChoice::Auto),
        }
    }

    pub(crate) fn is_tty(&self) -> bool {
        self.tty
    }

    pub(crate) fn paint(&self, text: &str, color: Rgb) -> String {
        if self.color {
            format!(
                "\x1b[38;2;{};{};{}m{text}\x1b[0m",
                color.0, color.1, color.2
            )
        } else {
            text.to_string()
        }
    }

    // Terminal output is best-effort: a broken pipe must not abort compression.
    pub(crate) fn rewrite(out: &mut dyn Write, line: &str) {
        let _ = write!(out, "\r\x1b[2K{line}");
        let _ = out.flush();
    }

    pub(crate) fn rule(&self, out: &mut impl Write, label: &str) {
        let fill_len = WIDTH.saturating_sub(label.chars().count() + 8);
        let prefix = format!("{H}{H}");
        let fill: String = std::iter::repeat_n(H, fill_len).collect();
        let _ = writeln!(
            out,
            "  {}  {}  {}",
            self.paint(&prefix, BLUE),
            self.paint(label, FOREGROUND),
            self.paint(&fill, BLUE),
        );
    }

    pub(crate) fn group(&self, out: &mut impl Write, name: &str) {
        let _ = writeln!(out);
        let _ = writeln!(out, "  {}", self.paint(name, FOREGROUND));
    }

    pub(crate) fn row(&self, out: &mut impl Write, label: &str, value: &str, color: Rgb) {
        let padded = pad(label, 13);
        let _ = writeln!(
            out,
            "  {}{}",
            self.paint(&padded, CYAN),
            self.paint(value, color)
        );
    }

    pub(crate) fn error(
        &self,
        out: &mut impl Write,
        title: &str,
        detail: Option<&str>,
        hint: Option<&str>,
    ) {
        let header = format!("  {CROSS}  {title}");
        let _ = writeln!(out, "{}", self.paint(&header, RED));
        for (text, color) in [(detail, FOREGROUND), (hint, CYAN)] {
            if let Some(line_text) = text {
                let line = format!("     {line_text}");
                let _ = writeln!(out, "{}", self.paint(&line, color));
            }
        }
    }
}

// ── Functions ────────────────────────────────────────────────────────────────
pub(crate) fn pad(text: &str, width: usize) -> String {
    format!("{text:<width$}")
}

pub(crate) fn wrap(text: &str, max: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0;
    for word in text.split_whitespace() {
        let word_chars = word.chars().count();
        if current.is_empty() {
            current.push_str(word);
            current_chars = word_chars;
        } else if current_chars + 1 + word_chars <= max {
            current.push(' ');
            current.push_str(word);
            current_chars += 1 + word_chars;
        } else {
            lines.push(current);
            current = word.to_string();
            current_chars = word_chars;
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}
