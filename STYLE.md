# Rust Style Guide

Aesthetics-only cleanup guide for Rust code. Behavior never changes; looks always improve.
It covers the common 90%. For anything not covered, pick the option that reads cleanest and move on.

## 1. Cleanup procedure

1. `cargo clippy --fix --allow-dirty --all-targets` for the mechanical fixes.
2. Apply this guide file by file. Behavior stays identical.
3. `cargo fmt --all`
4. `cargo clippy --all-targets --all-features -- -D warnings`
5. `cargo test`

Agent rules:

- Do not ask about style choices. Pick the cleaner option and continue.
- Do not add comments to explain your own cleanup.
- Do not rename public API without listing it in the final report.
- Finish with a short report: files split, helpers extracted, anything left undone.

## 2. Tooling

`rustfmt.toml`

```toml
edition                  = "2024"
max_width                = 100
newline_style            = "Unix"
use_field_init_shorthand = true
use_try_shorthand        = true
```

`Cargo.toml`

```toml
[lints.rust]
unsafe_code = "forbid"

[lints.clippy]
all                      = { level = "warn", priority = -1 }
pedantic                 = { level = "warn", priority = -1 }
unwrap_used              = "warn"
dbg_macro                = "warn"
todo                     = "warn"
module_name_repetitions  = "allow"
missing_errors_doc       = "allow"
missing_panics_doc       = "allow"
must_use_candidate       = "allow"
```

`clippy.toml`

```toml
allow-unwrap-in-tests = true
```

Only stable rustfmt options. Never `#[allow(...)]` a lint to silence it; fix the code, or allow it
once in `Cargo.toml` with a reason.

## 3. File layout

Top to bottom, always in this order, skipping what is absent:

1. `//!` one-line module doc (only if the file name does not explain itself)
2. `use` groups
3. Constants
4. Types (struct, enum, trait)
5. Impls
6. Public functions
7. Helpers (private)
8. Tests

Public before private. Inside an `impl`: constructors, accessors, mutators, private methods.

Imports: three groups separated by one blank line: `std`, external crates, then
`crate` / `super` / `self`. Alphabetical within each group. One path per line, never nested braces.
No globs, except `super::*` in test modules and `prelude::*`.

## 4. Section banners

A file with two or more sections gets banners. Names come from this fixed vocabulary:
`Constants`, `Types`, `Traits`, `Impls`, `Functions`, `Helpers`. Tests use `mod tests`, no banner.

Format: `// ── Name ` followed by `─` up to column 80. One blank line above, none below.
Never inside a function.

```rust
use std::path::Path;

// ── Constants ────────────────────────────────────────────────────────────────
const RETRY_LIMIT: u32 = 3;

// ── Types ────────────────────────────────────────────────────────────────────
pub struct Job {
    path: PathBuf,
}

// ── Functions ────────────────────────────────────────────────────────────────
pub fn run(job: &Job) -> Result<()> {
    ...
}

// ── Helpers ──────────────────────────────────────────────────────────────────
fn resolve(path: &Path) -> PathBuf {
    ...
}
```

## 5. Columns

Align when three or more consecutive lines share a shape: const tables (one array), enum variants,
struct fields, struct literals, match arms, `let` runs, trailing comments, test cases.

Separate `const` and `static` items are never aligned. They follow plain rustfmt.

```rust
// ── Types ────────────────────────────────────────────────────────────────────
#[rustfmt::skip]
pub struct Config {
    pub host:    String,
    pub port:    u16,
    pub verbose: bool,
}

#[rustfmt::skip]
const LIMITS: &[(&str, u32)] = &[
    ("small",    64),
    ("medium",  256),
    ("large",  1024),
];

#[rustfmt::skip]
fn weight(level: Level) -> u32 {
    match level {
        Level::Low    => 1,
        Level::Medium => 5,
        Level::High   => 10,
    }
}
```

Rules:

- Put `#[rustfmt::skip]` on the smallest item or statement that holds the block.
- Consecutive `let` lines cannot share one attribute, so the whole function gets it. Keep such
  functions small.
- Never put it on a tail expression (unstable). Bind it with `let`, or skip the function.
- Never skip a file, a module, or code around real logic.
- Pad so the right-hand column starts at the same character, one space after the longest left side.
- Text left-aligned, numbers right-aligned.
- Blank lines break a block. Each block aligns on its own.
- `cargo fmt` will not realign these. After any edit, realign the whole block by hand.

## 6. Whitespace and shape

- Width: `max_width = 100`, aim for 90.
- One blank line between items. Inside functions, group lines into paragraphs of 2 to 6 lines
  separated by one blank line. No blank line at the start or end of a block.
- Chains and struct literals: rustfmt decides. Long ones go one call or field per line, with a
  leading dot on chains. Short ones stay inline. Never hand-collapse or hand-expand against it.
- Trailing comma on every multi-line list.
- Multiple `where` bounds: one per line.
- Numbers: `1_000_000`, `0xFF`. Magic numbers become named constants, with the unit in the type
  (`Duration`) or the name (`TIMEOUT_MS`).
- Inline format args: `"{name}"`, not `"{}", name`.

## 7. Files and splitting

- Hard limit: 300 lines per file, tests included.
- Split by responsibility, not by line count. A file with two jobs splits even when short.
- Use `foo.rs` next to a `foo/` directory. Never `mod.rs`.
- One primary type per file, with its impls and small private companions. The file is named after it.
- `lib.rs` and `main.rs` hold module declarations, re-exports and `main` only.
- No `utils.rs`, `helpers.rs`, `common.rs`, `misc.rs`, `types.rs`. Name files after what they contain
  (`retry.rs`, `paths.rs`).
- Children are private `mod x;` and re-exported with `pub use`. Prefer `pub(crate)` over `pub`.
- When tests push a file past 300 lines, move them to `foo/tests.rs` with `#[cfg(test)] mod tests;`.

## 8. Functions and helpers

- Target 30 lines, hard cap 50. One level of abstraction per function.
- Nesting depth 3 at most. Flatten with early returns, `let ... else` and `?`.
- Four parameters at most. More means a params struct or a builder.
- No `bool` parameters. Use a two-variant enum (`Overwrite::Yes`).
- Extract a helper when a block has a nameable purpose or appears twice. Never for a one-liner used once.
- Helpers are private, live under the `Helpers` banner, and follow call order.
- Tiny local logic (3 lines or fewer) is a closure, not a function.
- A helper shared across files lives in the module that owns the concept, never in a utils file.
- No function that only forwards to another call.

## 9. No copy-paste

- Blocks that differ only in data become a table and a loop.
- Blocks that differ only in type become a generic or a trait.
- Blocks that differ in one branch take a parameter or a closure.
- Three similar `if` or `match` arms with the same shape: collapse them.

## 10. No raw commands in Rust code

Code reads as Rust. Foreign languages and command lines never appear as string literals in logic.

- SQL: a query builder or the ORM's typed DSL, or a `.sql` file loaded with `query_file!` or
  `include_str!`. No inline SQL strings.
- Subprocesses: one wrapper module with a typed builder; flags are enum variants or methods, and call
  sites never see `"-c:v"`.
  ```rust
  Ffmpeg::new()
      .input(&source)
      .video_codec(VideoCodec::H264)
      .output(&target)
      .run()?;
  ```
- JSON: derive `Serialize` on a struct. No hand-written JSON strings.
- HTML: a template engine, not `format!`.
- Paths: `Path::join`, never string concatenation.
- If a string literal needs an escaped quote, it is in the wrong place. Move it behind a constant,
  a file, or a type.
- Regexes: named `static` with `LazyLock`, in the Constants section.
- Allowed: log lines, user-facing messages, error messages.

## 11. Idioms

- `?` over `match` on `Result`. `let Some(x) = opt else { return ... };`. `if let`. `matches!`.
- Iterator chains over index loops. After four adaptors, name an intermediate.
- Conversions through `From`, `TryFrom`, `FromStr`, `Default`, or derives. No casts with `as`.
- Parameters borrow (`&str`, `&[T]`, `&Path`, `impl AsRef<Path>`). Return values are owned.
- No needless `clone`, `mut`, `return`, `&`, or `Box<dyn>`.
- No `unwrap` or `expect` outside tests. `expect` only on a proven invariant, with a why-message.
- Errors: a `thiserror` enum in libraries, `anyhow` in binaries. Messages lowercase, no trailing period.
- Enums over booleans and strings. Newtypes for ids and units.
- Derive order: `Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default`, then serde.
- Smallest visibility that compiles.

## 12. Comments

- Comments explain why: a constraint, workaround, invariant or tradeoff. Never what.
- Own line above the code. Inside a column block (enum, struct, table), trailing comments
  are aligned in a column instead.
- Start with a capital letter and end with a period.
- Behavior the name and signature do not explain gets one `///` line above the signature, not a
  comment inside the body. No `# Errors` or `# Panics` sections.
- `//` inside a body is for a constraint, workaround or invariant at that exact line.
- No commented-out code. No ASCII art besides the banners.
- `// TODO: <what and why>`, or leave it out.

## 13. Tests

- Test behavior, not implementation. One test per behavior. Names state it: `rejects_empty_name`.
- Three or more cases of the same shape: one table, one loop, and the input in the assert message.
- Do not test derives, getters, plain constructors, trivial arithmetic, anything the type system
  guarantees, or third-party code.
- Budget: roughly one test per public function plus one per distinct failure mode. A test module
  longer than the code it covers gets cut.
- Unit tests in `#[cfg(test)] mod tests` at the bottom of the file. Integration tests in `tests/`.
- `assert_eq!(actual, expected)`. Fixtures come from small builder functions inside the module.
- No `println!`. No `#[ignore]` without a reason.

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[rustfmt::skip]
    const CASES: &[(&str, u64)] = &[
        ("0",       0),
        ("1k",  1_000),
        ("2M",  2_000_000),
    ];

    #[test]
    fn parses_size_suffixes() {
        for (input, expected) in CASES {
            assert_eq!(parse_size(input), Ok(*expected), "input: {input}");
        }
    }
}
```

## 14. Naming

- Short and unambiguous. No stutter, no abbreviations beyond the standard ones.
- No `get_` prefix. Use `new`, `with_`, `into_`, `as_`, `to_` as the standard library does.
- Booleans read as questions: `is_`, `has_`, `can_`.
- Constants `SCREAMING_SNAKE_CASE`, with the unit in the name when the type does not carry it.

## 15. Final checklist

- [ ] No file over 300 lines. No `utils.rs`.
- [ ] No raw SQL, shell, or JSON strings in logic.
- [ ] Banners on files with two or more sections, 80 columns exactly.
- [ ] Column blocks aligned and each marked `#[rustfmt::skip]`.
- [ ] No duplicated blocks. No function past 50 lines or nesting past 3.
- [ ] No `unwrap` outside tests. No commented-out code.
- [ ] `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test` all clean.
