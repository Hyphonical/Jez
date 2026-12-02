# Jez 🗃️

Lossless LLM-powered text compression via neural arithmetic coding. Pure-Rust single binary on the Burn Flex backend.

## Why & how it works

Most compressors look for repeated strings and call it a day. `jez` asks the model to guess what's next, then only writes down the parts it got wrong.

Text is tokenized, fed through a small language model one token at a time, and each token is arithmetic-coded under the model's exact probability distribution for that position. When the model is confident, the token costs almost nothing — a few bits. When it's surprised, it pays the full price. Decompression replays the same guesses and reads the code back, bit for bit, so it comes out identical every time. No calls to `zlib` (or anything else) afterwards; the probability model *is* the compressor.

The round-trip only stays honest if encoder and decoder see the same numbers, so probabilities are quantized to a 2^24 CDF and the arithmetic coder runs at 32-bit precision. One fudged count and the stream desyncs, which is why batching defaults to 32 lanes (`--lanes` exists, but encoder and decoder must agree) and windows are 512 tokens.

Everything runs locally in a pure-Rust binary on Windows, Linux, and macOS. No API keys, no servers, no Python, no C/C++ runtime. Just the model doing its best impression of you.

## Installation

```sh
cargo install jez
```

`jez` needs its weights before it can do anything useful. Fetch them once:

```sh
jez download
```

That puts `model.safetensors` and `tokenizer.json` in `~/.jez`, where every later run finds them. Want them somewhere else? Point any command at it with `--model-dir <path>`, or drop in a `Supra-2.5-Pro-Base.safetensors` (or `model.safetensors`) plus `tokenizer.json` under `./model/` yourself.

Weights live at [SupraLabs/Supra2.5-Pro-Base](https://huggingface.co/SupraLabs/Supra2.5-Pro-Base) on Hugging Face. Without them `jez` will tell you exactly what's missing and exit before writing anything.

## Quick start

```sh
jez download
jez compress notes.txt
jez decompress notes.txt.jez
```

No output path? It guesses: compress writes `notes.txt.jez` next to the input, decompress strips `.jez` and gives you `notes.txt` back. Explicit paths work the same way.

Illustrative terminal session:

```text
$ jez compress notes.txt
ratio  0.241 (24.1%)
time   6.2 s
compress ✓ done

$ jez decompress notes.txt.jez
time   6.0 s
decompress ✓ done
```

Progress, ratio, and timing go to `stderr`, so the compressed file is all `jez` ever puts on `stdout` and you can pipe freely. Exit code is `0` on success and `1` on failure; `jez` never clobbers a partial file on a failed run.

## Usage

```text
jez <compress|decompress> [options] <input> [output]
jez download [options]
```

| Flag | What it does |
| --- | --- |
| `--model-dir <path>` | Directory with `*.safetensors` weights and `tokenizer.json` (default: `~/.jez`) |
| `--lanes <n>` | Batch width for compress/decompress (must match decode) |
| `--force` | Re-download model files even if present (`download` only) |
| `--no-color` | Plain output without color |
| `--help`, `-h` | Show help |
| `--version`, `-V` | Show the version |

Set `NO_COLOR` or pass `--no-color` when you want it quiet.

## Model & weights

Under the hood is a 65.1M-parameter Qwen3 model (`SupraLabs/Supra2.5-Pro-Base`): 12 layers, 640 hidden size, 16,384-token ByteLevel BPE vocabulary, 512-token context window, tied embeddings, RoPE. Inference is pure Rust on `burn` (Flex SIMD backend + Rayon), KV-cached, and driven by the model's log-softmax at every position — no temperature, no sampling, just the distribution.

The weights are never bundled in the crate (it would make it large and undownloadable through no fault of yours). `cargo install jez` gets you the binary; run `jez download` once for the ~256 MB `.safetensors` and `tokenizer.json`, then reuse them offline.

Compressed files are `JEZ1`-framed: a small header with the original length and per-window token counts, then one arithmetic-coded stream per window.

## Performance

On prose, logs, and code — the boring predictable stuff — expect roughly **25–35% of the original size**. Speed is about **500–800 tokens per second** on my CPU. Your mileage will vary hard: the more the model already knows what you're going to say, the smaller it gets and the faster it feels. Feed it random noise and it'll happily make it bigger.

## Limitations

- **Text only.** Input goes through `read_to_string`. Feed it binary junk and it errors instead of mangling it — byte-for-byte binary compression is out of scope.
- **CPU-only and slow.** SIMD + Rayon with no GPU backend. Small files are fine; a full book will make you a coffee.
- **512-token windows.** Each window restarts the model context. Very long-range repetition across windows isn't seen.
- **Unpredictable data expands.** Random text has high entropy, so the model can't help and the output can be larger than the input. `jez` is for prose, logs, and code — the boring repetitive stuff compressors dream about.
- **Needs its model.** No weights, no compression. Point it at the right folder.

## License & credits

Licensed under `AGPL-3.0-only` — see [LICENSE](LICENSE).

Built with `burn`, `tokenizers`, and the fine work of `SupraLabs`.
