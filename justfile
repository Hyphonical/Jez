# Jez: cargo-only project (no frontend).
set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

default: build

build:
    cargo build --release

dev:
    cargo run -- --help

backend:
    cargo run

[unix]
run *args: build
    ./target/release/jez {{args}}

[windows]
run *args: build
    .\target\release\jez.exe {{args}}

check:
    cargo fmt --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace --all-targets

[unix]
clean:
    cargo clean

[windows]
clean:
    cargo clean
