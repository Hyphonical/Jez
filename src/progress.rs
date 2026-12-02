//! Progress output is best-effort: ignored writes must not abort compression.

use std::io::Write;
use std::time::Duration;
use std::time::Instant;

use crate::palette::CYAN;
use crate::palette::FOREGROUND;
use crate::palette::GREEN;
use crate::term::Term;

// ── Constants ────────────────────────────────────────────────────────────────
const CELLS: usize = 15;
const DRAW_INTERVAL: Duration = Duration::from_millis(50);
const BYTES_PER_MIB: f64 = 1_048_576.0;
#[rustfmt::skip]
const LEFT:   char = '\u{27E8}';
#[rustfmt::skip]
const RIGHT:  char = '\u{27E9}';
#[rustfmt::skip]
const DASH:   char = '\u{2500}';
#[rustfmt::skip]
const REMAIN: char = '\u{2504}';
#[rustfmt::skip]
const KNOB:   char = '\u{25CB}';
#[rustfmt::skip]
const END:    char = '\u{25CF}';

// ── Types ────────────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    Tokens,
    Bytes,
}

#[rustfmt::skip]
pub(crate) struct Progress<'a> {
    term:      &'a Term,
    out:       &'a mut dyn Write,
    label:     &'a str,
    total:     usize,
    done:      usize,
    speed:     f64,
    last_draw: Instant,
    last_done: usize,
    drawn:     bool,
    closed:    bool,
    unit:      Unit,
}

// ── Impls ────────────────────────────────────────────────────────────────────
impl<'a> Progress<'a> {
    pub(crate) fn new(
        term: &'a Term,
        out: &'a mut dyn Write,
        label: &'a str,
        total: usize,
    ) -> Self {
        Self::with_unit(term, out, label, total, Unit::Tokens)
    }

    pub(crate) fn new_bytes(
        term: &'a Term,
        out: &'a mut dyn Write,
        label: &'a str,
        total: usize,
    ) -> Self {
        Self::with_unit(term, out, label, total, Unit::Bytes)
    }

    fn with_unit(
        term: &'a Term,
        out: &'a mut dyn Write,
        label: &'a str,
        total: usize,
        unit: Unit,
    ) -> Self {
        Self {
            term,
            out,
            label,
            total,
            done: 0,
            speed: 0.0,
            last_draw: Instant::now(),
            last_done: 0,
            drawn: false,
            closed: false,
            unit,
        }
    }

    pub(crate) fn update(&mut self, done: usize) {
        self.done = done.min(self.total);
        if !self.live() || self.closed || self.done >= self.total {
            return;
        }
        let now = Instant::now();
        let throttled = self.drawn && now.duration_since(self.last_draw) < DRAW_INTERVAL;
        if throttled {
            return;
        }
        self.record_speed(now);
        self.draw();
        self.last_draw = now;
        self.last_done = self.done;
        self.drawn = true;
    }

    pub(crate) fn finish(&mut self) {
        if !self.live() || self.closed {
            return;
        }
        self.done = self.total;
        self.draw();
        let _ = writeln!(self.out);
        self.closed = true;
    }

    fn live(&self) -> bool {
        self.term.is_tty() && self.total > 0
    }

    fn record_speed(&mut self, now: Instant) {
        let elapsed = now.duration_since(self.last_draw).as_secs_f64();
        let tokens = self.done.saturating_sub(self.last_done) as f64;
        if elapsed > 0.0 && tokens > 0.0 {
            let instant = tokens / elapsed;
            self.speed = if self.speed > 0.0 {
                self.speed * 0.8 + instant * 0.2
            } else {
                instant
            };
        }
    }

    fn draw(&mut self) {
        let line = self.line();
        Term::rewrite(&mut *self.out, &line);
    }

    fn line(&self) -> String {
        let percent = percent(self.done, self.total);
        let stats = match self.unit {
            Unit::Tokens if self.speed > 0.0 => {
                format!(
                    "{}/{} tok · {:.0} tok/s",
                    grouped(self.done),
                    grouped(self.total),
                    self.speed
                )
            }
            Unit::Tokens => format!(
                "{}/{} tok · — tok/s",
                grouped(self.done),
                grouped(self.total)
            ),
            Unit::Bytes if self.speed > 0.0 => {
                format!(
                    "{:.1}/{:.1} MiB · {:.1} MiB/s",
                    mib(self.done),
                    mib(self.total),
                    self.speed / BYTES_PER_MIB
                )
            }
            Unit::Bytes => format!("{:.1}/{:.1} MiB · — MiB/s", mib(self.done), mib(self.total)),
        };
        let label = self.term.paint(self.label, CYAN);
        let bar = self.bar();
        let percent_text = self.term.paint(&format!("{percent}%"), FOREGROUND);
        let stats_text = self.term.paint(&stats, CYAN);
        format!("  {label}  {bar}  {percent_text} · {stats_text}")
    }

    fn bar(&self) -> String {
        let open = self.term.paint(&LEFT.to_string(), CYAN);
        let close = self.term.paint(&RIGHT.to_string(), CYAN);
        if self.done >= self.total {
            let filled: String = std::iter::repeat_n(DASH, CELLS - 1).collect();
            let fill = self.term.paint(&filled, GREEN);
            let end = self.term.paint(&END.to_string(), FOREGROUND);
            return format!("{open}{fill}{end}{close}");
        }
        let fraction = self.done as f64 / self.total as f64;
        let index = (fraction * (CELLS - 1) as f64).round() as usize;
        let filled: String = std::iter::repeat_n(DASH, index).collect();
        let remain: String = std::iter::repeat_n(REMAIN, CELLS - 1 - index).collect();
        let fill = self.term.paint(&filled, GREEN);
        let knob = self.term.paint(&KNOB.to_string(), FOREGROUND);
        let rest = self.term.paint(&remain, CYAN);
        format!("{open}{fill}{knob}{rest}{close}")
    }
}

impl Drop for Progress<'_> {
    fn drop(&mut self) {
        if self.live() && self.drawn && !self.closed {
            let _ = writeln!(self.out);
        }
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────
fn percent(done: usize, total: usize) -> u32 {
    if total == 0 {
        return 100;
    }
    ((done as f64 / total as f64) * 100.0).round() as u32
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / BYTES_PER_MIB
}

fn grouped(value: usize) -> String {
    let digits = value.to_string();
    let bytes = digits.as_bytes();
    let mut out = String::new();
    for (index, byte) in bytes.iter().enumerate() {
        if index > 0 && (bytes.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(char::from(*byte));
    }
    out
}
