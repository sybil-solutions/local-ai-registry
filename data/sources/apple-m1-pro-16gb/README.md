# Apple M1 Pro 16 GB — owner-machine evidence

Owner-machine evidence for the new hardware card `registry/cards/apple/apple-m1-pro-16gb.json` and all 13 qualified recipes in this PR (`llama.cpp` b12600 Metal and `oMLX 0.8.0` MLX 4-bit).

All 13 qualification proofs were run on the same Mac (`MacBookPro18,1`, Apple M1 Pro 10-core CPU / 16-core GPU, 16 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`, ~10.67 GiB recommended working set), using `lab/lab.py try --on endpoint` (`335a3c24` for the 6 Round 1 runs on 2026-11-27; re-verified at current `main` `f57651e9` with the `89f65222` reasoning gate for all 7 Round 2 runs on 2026-12-02 / 2026-12-03).

## Recipe-kit parity note (macOS / Metal)

[`local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) (`ef9782c`) tools `probe.py` and `memwatch.sh` are Linux-only (`/proc/cpuinfo`, `/proc/meminfo`), and `sweep.py` / `score_ref_panel.py` require SGLang endpoints and container digests. Following upstream Apple Silicon precedent (`data/sources/apple-m1-max-32gb/`), this directory provides the macOS stand-ins alongside all 13 byte-identical raw run records in `lab/runs/`:

- [`host.json`](host.json) — sanitized machine facts and measured MLX Metal roofline (stand-in for `probe.py`)
- `lab/runs/apple-m1-pro-16gb.*.json` — all 13 raw 6-gate qualification transcripts, each hashing (without trailing newline) to its recipe's `proof[0].log`
- `evidence/<run>/server.log` and `evidence/<run>/lab.log` — sanitized launch and gate logs for all 13 runs (absolute paths replaced with `<workdir>` / `$HOME`)
- `evidence/<run>/memwatch.jsonl` — macOS `vm_stat`, swap, server RSS, and free-disk telemetry parsed from the raw 5 s `memory.jsonl` captures for all 13 runs (stand-in for `memwatch.sh`)

### Compliance checks
- **No output caps:** All 11 `llama.cpp` launches run uncapped (`-n` / `--n-predict` unset); both `oMLX 0.8.0` launches set `max_tokens` equal to `max_context_window` (`65536` / `131072`) and `thinking_budget_enabled: false`.
- **No clock/power/wired-limit modifications:** AC default power profile, `iogpu.wired_limit_mb=0`.
- **Exact cryptographic pins:** All HF weights pinned to full 40-hex commit hashes; `llama.cpp` b12600 tarball and `oMLX 0.8.0` wheel pinned by SHA-256. Every `proof[0].launch_sha256` matches `lab.launch_hash(lab.render(recipe))` unchanged.

## Recorded proofs & memory telemetry

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Memory telemetry (`memwatch.jsonl`) |
| --- | --- | ---: | ---: | ---: | --- |
| `lfm3-vl-2b.llama.cpp.125k.json` | `sha256:9040618523e9340c` | 110.2 | 592 | 89,702 | wired 1.72 -> 7.87 GiB; RSS 3.13 GiB; dSwapout 13,380 (42 samples) |
| `lfm2.5-24b-a2b.llama.cpp.128k.json` | `sha256:8d8b5d9aad91a7f6` | 61.8 | 306 | 91,882 | wired 1.69 -> 12.10 GiB; RSS 9.73 GiB; dSwapout 0 (75 samples) |
| `groot-19b-a3b.llama.cpp.128k.q4-0.json` | `sha256:d41a535093a9ef74` | 46.0 | 150 | 106,252 | wired 2.13 -> 13.15 GiB; RSS 7.16 GiB; dSwapout 36,336 (174 samples) |
| `nemotron-3.5-bolt-e4b.llama.cpp.64k.json` | `sha256:aaa26fee477e4cac` | 44.4 | 220 | 52,589 | wired 3.57 -> 9.60 GiB; RSS 6.64 GiB; dSwapout 0 (55 samples) |
| `ornith-1.5-9b.omlx.64k.mlx-4bit-64k-x2.json` | `sha256:4f78b7f606790d5e` | 33.9 | 136 | 52,583 | wired 1.64 -> 10.71 GiB; RSS 5.40 GiB; dSwapout 0 (158 samples) |
| `qwen3.5-9b.omlx.128k.mlx-4bit-llm.json` | `sha256:96472560e3a53aa5` | 33.7 | 120 | 106,252 | wired 1.68 -> 13.29 GiB; RSS 5.43 GiB; dSwapout 0 (206 samples) |
| `gemma-4-26b-a4b.llama.cpp.64k.ud-iq2-m-gpu100.json` | `sha256:02ba1313b3f665b9` | 28.6 | 62 | 52,589 | wired 2.13 -> 13.20 GiB; RSS 10.19 GiB; dSwapout 6,580 (191 samples) |
| `ornith-1.5-9b.llama.cpp.128k.json` | `sha256:164ccd437497bee6` | 27.3 | 141 | 106,252 | wired 1.96 -> 11.46 GiB; RSS 6.37 GiB; dSwapout 5,456 (165 samples) |
| `bonsai-2-9b.llama.cpp.256k.json` | `sha256:7aba06cbfffd37a4` | 26.9 | 60 | 213,570 | wired 3.23 -> 12.15 GiB; RSS 6.99 GiB; dSwapout 207,716 (729 samples) |
| `gemma-4-26b-a4b.llama.cpp.64k.ud-iq3-s-ncmoe6.json` | `sha256:4aaef6bc34d91793` | 25.5 | 80 | 52,589 | wired 1.73 -> 12.36 GiB; RSS 11.08 GiB; dSwapout 4,860 (153 samples) |
| `gemma-4-12b.llama.cpp.64k.qat-q4-0-mtp2.json` | `sha256:1e0f54b8faaac9c3` | 20.7 | 40 | 52,589 | wired 1.63 -> 10.27 GiB; RSS 7.97 GiB; dSwapout 0 (285 samples) |
| `qwen3.5-9b.llama.cpp.128k.json` | `sha256:6e572426902e32fd` | 20.6 | 115 | 106,252 | wired 1.90 -> 11.61 GiB; RSS 7.47 GiB; dSwapout 6,852 (214 samples) |
| `gemma-4-12b.llama.cpp.64k.json` | `sha256:bfcece3dd263574e` | 18.0 | 50 | 52,589 | wired 1.98 -> 10.09 GiB; RSS 5.57 GiB; dSwapout 0 (231 samples) |

*Note on `gemma-4-26b-a4b` `UD-IQ3_S`: Upgraded from `--n-cpu-moe 2` (`24.5` tok/s) to `--n-cpu-moe 6` (`25.5` tok/s decode, `80` tok/s prefill, `12.36 GiB` peak wired) during the 2026-12-02/03 `lab@f57651e9` compliance pass, where all 7 Round 2 recipes passed 2/2 independent 6-gate runs with full `memwatch.jsonl` capture.*
