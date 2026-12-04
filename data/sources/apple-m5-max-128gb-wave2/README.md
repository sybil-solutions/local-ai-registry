# Apple M5 Max 128 GB — Wave 2 Batch 1 owner-machine evidence

Owner-machine evidence for the 8 new Apple M5 Max 128 GB recipes across 7 models in this PR (`TensorFold @f38491ee`, `oMLX 0.8.4`, `mlx-serve 26.11.4`, and `llama.cpp b12843` Metal):

- `registry/recipes/apple/apple-m5-max-128gb/nemotron-3.5-lightning-30b-a3b.tensorfold.256k.4bit-mtp.json`
- `registry/recipes/apple/apple-m5-max-128gb/ornith-1.5-35b-a3b.llama.cpp.256k.f16kv-mtp1-p0-b12843.json`
- `registry/recipes/apple/apple-m5-max-128gb/groot-19b-a3b.llama.cpp.256k.q4-k-m-b12843.json`
- `registry/recipes/apple/apple-m5-max-128gb/gemma-4-26b-a4b.mlx-serve.256k.qat4-assistant.json`
- `registry/recipes/apple/apple-m5-max-128gb/welp-35b-a3b.llama.cpp.256k.b12843.json`
- `registry/recipes/apple/apple-m5-max-128gb/flint-40b-a2.5b.llama.cpp.64k.b2048-ub2048-b12843.json`
- `registry/recipes/apple/apple-m5-max-128gb/gemma-4-26b-a4b.omlx.256k.qat4-vlm-mtp.json`
- `registry/recipes/apple/apple-m5-max-128gb/swift-1.5-qwen3.8-27b.omlx.128k.a8-mtp.json`

All 8 qualification proofs were run end-to-end on the same Mac (`Mac17,6`, Apple M5 Max 18-core CPU / 40-core GPU, 128 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`), using current `main`'s `lab/lab.py try --on endpoint` (`f57651e9`, including the `89f65222` reasoning gate).

## Recipe-kit parity & compliance checks (macOS / Metal)

[`local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) (`ef9782c`) tools `probe.py` and `memwatch.sh` are Linux-only (`/proc/cpuinfo`, `/proc/meminfo`), and `sweep.py` / `score_ref_panel.py` require SGLang endpoints and container digests. Following upstream Apple Silicon precedent (`data/sources/apple-m1-max-32gb/`), this directory provides the macOS equivalents alongside all 8 byte-identical raw run records in `lab/runs/`:

- [`host.json`](host.json) — sanitized machine facts (stand-in for `probe.py`)
- [`pip-freeze-omlx084.txt`](pip-freeze-omlx084.txt) — pinned Python environment for the `oMLX 0.8.4` venv
- `lab/runs/apple-m5-max-128gb.*.json` — all 8 byte-identical 6-gate qualification transcripts hashing directly to `proof[0].log`
- `evidence/<run>/memwatch.jsonl` — 1 Hz macOS `vm_stat`, swap, server RSS, and free-disk telemetry across all 8 runs (`0` swapouts across every run; stand-in for `memwatch.sh`)
- `evidence/<run>/server.log` and `evidence/<run>/lab.log` — sanitized launch and gate logs (absolute paths replaced with `<workdir>` / `$HOME`)

### Compliance verification
- **Zero output caps:** All `llama.cpp`, `TensorFold`, and `mlx-serve` launches run uncapped; both `oMLX 0.8.4` launches set `max_tokens == max_context_window` (`131072` / `262144`) and `thinking_budget_enabled: false`.
- **Zero OS swapouts (8/8 runs):** Every 1 Hz `memwatch.jsonl` series recorded `swapouts_delta = 0`, peak wired `23.66–35.28 GiB` out of `128 GB` unified memory.
- **Exact cryptographic pins:** All HF model and drafter weights pinned to full 40-hex commit hashes; `oMLX 0.8.4` wheel and `mlx-serve 26.11.4` tarball pinned by SHA-256; `TensorFold` pinned to `ashhart/TensorFold@f38491ee6bc12b856d409917e5fc4a8b2ca1f3a0`; `llama.cpp` pinned to official `b12843` macOS arm64 release tarball.
- **80%-depth long-context needle (`kit_needle`):** Verified immediately after `lab.py` on `nemotron-3.5-lightning-30b-a3b` (`121,200` tok, PASS `2833-8957` in `41.6s`), `groot-19b-a3b` (`196,376` tok, PASS `1843-4649` in `221.2s`), and `swift-1.5-qwen3.8-27b` (`116,819` tok, PASS `2833-8957` in `161.9s`).

## Recorded proofs & 1 Hz memory telemetry (`lab@f57651e9`)

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Wired (`start -> peak`) | Peak RSS | `dSwapout` | Samples |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `nemotron-3.5-lightning-30b-a3b.tensorfold.256k.4bit-mtp.json` | `sha256:7b3d482ebc1a0ea2` | 279.7 | 2,117 | 213,575 | 5.94 -> 30.16 GiB | 20.27 GiB | 0 | 157 |
| `ornith-1.5-35b-a3b.llama.cpp.256k.f16kv-mtp1-p0-b12843.json` | `sha256:b9b2ee814db1b472` | 139.9 | 745 | 213,570 | 5.79 -> 35.28 GiB | 34.71 GiB | 0 | 291 |
| `groot-19b-a3b.llama.cpp.256k.q4-k-m-b12843.json` | `sha256:9448c136fa58c745` | 139.7 | 822 | 213,570 | 5.96 -> 23.66 GiB | 22.49 GiB | 0 | 508 |
| `gemma-4-26b-a4b.mlx-serve.256k.qat4-assistant.json` | `sha256:1a87eacefbfaa2ff` | 126.3 | 982 | 213,576 | 5.79 -> 30.73 GiB | 15.08 GiB | 0 | 233 |
| `welp-35b-a3b.llama.cpp.256k.b12843.json` | `sha256:43fb97b3806e3a15` | 125.8 | 819 | 213,570 | 5.80 -> 24.86 GiB | 24.11 GiB | 0 | 293 |
| `flint-40b-a2.5b.llama.cpp.64k.b2048-ub2048-b12843.json` | `sha256:8a3794a69dd539cb` | 113.5 | 2,035 | 43,132 | 5.79 -> 32.25 GiB | 27.57 GiB | 0 | 41 |
| `gemma-4-26b-a4b.omlx.256k.qat4-vlm-mtp.json` | `sha256:77f3c39adc03f67b` | 79.5 | 1,383 | 213,576 | 5.78 -> 30.09 GiB | 16.74 GiB | 0 | 186 |
| `swift-1.5-qwen3.8-27b.omlx.128k.a8-mtp.json` | `sha256:3abd87f0adbdd9c9` | 57.1 | 743 | 106,294 | 5.96 -> 33.67 GiB | 16.85 GiB | 0 | 433 |
