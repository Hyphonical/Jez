// ── Constants ────────────────────────────────────────────────────────────────
#[rustfmt::skip]
pub(crate) const FOREGROUND: Rgb = Rgb(0xFF, 0xFF, 0xD4);
#[rustfmt::skip]
pub(crate) const GREEN:      Rgb = Rgb(0xAF, 0xB9, 0x7A);
#[rustfmt::skip]
pub(crate) const RED:        Rgb = Rgb(0xC0, 0x6D, 0x44);
#[rustfmt::skip]
pub(crate) const BLUE:       Rgb = Rgb(0x44, 0x47, 0x4A);
#[rustfmt::skip]
pub(crate) const CYAN:       Rgb = Rgb(0x77, 0x83, 0x85);

// ── Types ────────────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rgb(pub(crate) u8, pub(crate) u8, pub(crate) u8);
