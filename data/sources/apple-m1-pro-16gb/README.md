# Apple M1 Pro 16 GB — owner-machine evidence

Owner-machine evidence for the new hardware card `registry/cards/apple/apple-m1-pro-16gb.json` and all 13 qualified recipes in this PR (`llama.cpp` b12600 Metal and `oMLX 0.8.0` MLX 4-bit).

All 13 qualification proofs were run on the same Mac (`MacBookPro18,1`, Apple M1 Pro 10-core CPU / 16-core GPU, 16 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`, ~10.67 GiB recommended working set), using `lab/lab.py try --on endpoint` at `335a3c24`.

## Recipe-kit parity note (macOS / Metal)

[`local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) (`ef9782c`) tools `probe.py` and `memwatch.sh` are Linux-only (`/proc/cpuinfo`, `/proc/meminfo`), and `sweep.py` / `score_ref_panel.py` require SGLang endpoints and container digests. Following upstream Apple Silicon precedent (`data/sources/apple-m1-max-32gb/`), this directory provides the macOS stand-ins alongside all 13 byte-identical raw run records in `lab/runs/`:

- [`host.json`](host.json) — sanitized machine facts and measured MLX Metal roofline (stand-in for `probe.py`)
- `lab/runs/apple-m1-pro-16gb.*.json` — all 13 raw 6-gate qualification transcripts, each hashing (without trailing newline) to its recipe's `proof[0].log`
- `evidence/<run>/server.log` and `evidence/<run>/lab.log` — sanitized launch and gate logs for all 13 runs (absolute paths replaced with `<workdir>` / `$HOME`)
- `evidence/<run>/memwatch.jsonl` — macOS `vm_stat`, swap, server RSS, and free-disk telemetry parsed from the raw 5 s `memory.jsonl` captures for the 6 Round 1 runs (stand-in for `memwatch.sh`)

### Compliance checks
- **No output caps:** All 11 `llama.cpp` launches run uncapped (`-n` / `--n-predict` unset); both `oMLX 0.8.0` launches set `max_tokens` equal to `max_context_window` (`65536` / `131072`) and `thinking_budget_enabled: false`.
- **No clock/power/wired-limit modifications:** AC default power profile, `iogpu.wired_limit_mb=0`.
- **Exact cryptographic pins:** All HF weights pinned to full 40-hex commit hashes; `llama.cpp` b12600 tarball and `oMLX 0.8.0` wheel pinned by SHA-256. Every `proof[0].launch_sha256` matches `lab.launch_hash(lab.render(recipe))` unchanged.

## Recorded proofs & memory telemetry

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Memory telemetry |
| --- | --- | ---: | ---: | ---: | --- |
| `lfm3-vl-2b.llama.cpp.125k.json` | `sha256:9040618523e9340c` | 110.2 | 592 | 89,702 | wired 1.7 -> 7.9 GiB; RSS 3.13 GiB; dSwapout 13,380 (`memwatch.jsonl`) |
| `lfm2.5-24b-a2b.llama.cpp.128k.json` | `sha256:354ea20982573c3c` | 61.8 | 292 | 91,882 | peak RSS 4.75 GiB (Round 2 `result.json`; time-series queued overnight) |
| `groot-19b-a3b.llama.cpp.128k.q4-0.json` | `sha256:c58d854dcc58ab8d` | 44.7 | 157 | 106,252 | peak RSS 6.24 GiB (Round 2 `result.json`; time-series queued overnight) |
| `nemotron-3.5-bolt-e4b.llama.cpp.64k.json` | `sha256:aaa26fee477e4cac` | 44.4 | 220 | 52,589 | wired 3.6 -> 9.6 GiB; RSS 6.64 GiB; dSwapout 0 (`memwatch.jsonl`) |
| `qwen3.5-9b.omlx.128k.mlx-4bit-llm.json` | `sha256:43d22d21a40c623c` | 33.7 | 116 | 106,252 | peak RSS 4.31 GiB (Round 2 `result.json`; time-series queued overnight) |
| `ornith-1.5-9b.omlx.64k.mlx-4bit-64k-x2.json` | `sha256:5bcf13dbb1baace7` | 33.3 | 56 | 52,583 | peak RSS 5.41 GiB (Round 2 `result.json`; time-series queued overnight) |
| `gemma-4-26b-a4b.llama.cpp.64k.ud-iq2-m-gpu100.json` | `sha256:331520ad14ae95a4` | 28.6 | 86 | 52,589 | peak RSS 10.13 GiB (Round 2 `result.json`; time-series queued overnight) |
| `ornith-1.5-9b.llama.cpp.128k.json` | `sha256:164ccd437497bee6` | 27.3 | 141 | 106,252 | wired 2.0 -> 11.5 GiB; RSS 6.37 GiB; dSwapout 5,456 (`memwatch.jsonl`) |
| `bonsai-2-9b.llama.cpp.256k.json` | `sha256:7aba06cbfffd37a4` | 26.9 | 60 | 213,570 | wired 3.2 -> 12.2 GiB; RSS 6.99 GiB; dSwapout 207,716 (`memwatch.jsonl`) |
| `gemma-4-26b-a4b.llama.cpp.64k.ud-iq3-s-ncmoe2.json` | `sha256:b52462e9f80b2ac8` | 24.5 | 80 | 52,589 | peak RSS 11.1 GiB (Round 2 `result.json`; time-series queued overnight) |
| `gemma-4-12b.llama.cpp.64k.qat-q4-0-mtp2.json` | `sha256:1084b3a226bfc9c1` | 20.8 | 41 | 52,589 | peak RSS 7.75 GiB (Round 2 `result.json`; time-series queued overnight) |
| `qwen3.5-9b.llama.cpp.128k.json` | `sha256:6e572426902e32fd` | 20.6 | 115 | 106,252 | wired 1.9 -> 11.6 GiB; RSS 7.47 GiB; dSwapout 6,852 (`memwatch.jsonl`) |
| `gemma-4-12b.llama.cpp.64k.json` | `sha256:bfcece3dd263574e` | 18.0 | 50 | 52,589 | wired 2.0 -> 10.1 GiB; RSS 5.57 GiB; dSwapout 0 (`memwatch.jsonl`) |

*Note on Round 2 telemetry: The 7 Round 2 runs captured `server.log`, `lab.log`, `lab/runs/*.json`, and `peak_rss_gib` in `result.json`, but did not write a `memory.jsonl` time series or `pip-freeze.txt`. An overnight GPU pass on M1 Pro is queued to collect full `memwatch.jsonl` time series, `pip-freeze.txt`, and fresh proofs under current `main`'s `lab/lab.py` (`89f65222` reasoning gate).*
