# Apple M2 8 GB — owner-machine evidence

Owner-machine evidence for the new hardware card `registry/cards/apple/apple-m2-8gb.json` and all 5 qualified recipes in this PR (`llama.cpp` b12843 Metal and `oMLX 0.8.4` MLX 4-bit).

All 10 qualification proofs (2 independent 6-gate passes per recipe) were run on the same fanless Mac (`Mac14,15`, Apple M2 8-core CPU / 10-core GPU, 8 GB unified memory, macOS 15.8.3) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`, ~5.33 GiB recommended working set), using current `main`'s `lab/lab.py try --on endpoint` (`f57651e9`, including the `89f65222` reasoning gate). Note that `lab.py` exempts `<= 8 GB` cards from the 128K KV floor (`KV_FLOOR_ABOVE_VRAM_GB = 8`), so 32K–64K recipes fit cleanly alongside 128K recipes for 1.7B–2B models.

## Recipe-kit parity note (macOS / Metal)

[`local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) (`ef9782c`) tools `probe.py` and `memwatch.sh` are Linux-only (`/proc/cpuinfo`, `/proc/meminfo`), and `sweep.py` / `score_ref_panel.py` require SGLang endpoints and container digests. Following upstream Apple Silicon precedent (`data/sources/apple-m1-max-32gb/`), this directory provides the macOS equivalents alongside all 10 byte-identical raw run records in `lab/runs/`:

- [`host.json`](host.json) — sanitized machine facts and measured MLX Metal roofline (`91.0 GB/s` sustained R+W, `3.36 TFLOP/s` FP16 GEMM; stand-in for `probe.py`)
- `lab/runs/apple-m2-8gb.*.json` — all 10 raw 6-gate qualification transcripts (2/2 independent passes per recipe), each hashing (without trailing newline) to its recipe's `proof[*].log`
- `evidence/<run>/server.log` and `evidence/<run>/lab.log` — sanitized launch and gate logs for all 10 runs (absolute paths, username, and hostname replaced with `<workdir>` / `$HOME` / `<host>`)
- `evidence/<run>/memwatch.jsonl` — 5 s macOS `vm_stat`, swap, server RSS, and free-disk telemetry parsed from raw captures for all 10 runs (stand-in for `memwatch.sh`)

### Compliance checks
- **Zero output caps:** All 4 `llama.cpp` launches run uncapped (`-n` / `--n-predict` unset); the `oMLX 0.8.4` launch sets `max_tokens: 32768 == max_context_window` and `thinking_budget_enabled: false`.
- **No clock/power/wired-limit modifications:** AC default power profile, `iogpu.wired_limit_mb=0`, fanless chassis with 45 s thermal settle between jobs.
- **Exact cryptographic pins:** All HF weights pinned to full 40-hex commit hashes; `oMLX 0.8.4` wheel pinned by SHA-256; every `proof[*].launch_sha256` matches `lab.launch_hash(lab.render(recipe))` unchanged.
- **Sustained stability (15-minute multi-turn soaks):** All 5 recipes also completed independent 15-minute multi-turn soaks on the same Mac with `0` errors (`LFM3-1.7B`: `61.7 tok/s`, 53 turns; `Bonsai-2-9B`: `15.9 tok/s`, 12 turns; `LFM2.5-8B-A1B`: `67.3 tok/s`, 57 turns; `LFM3-VL-2B`: `64.9 tok/s`, 51 turns; `Nemotron-3.5-Bolt-E4B`: `21.3 tok/s`, 25 turns).

## Recorded proofs & memory telemetry (`lab@f57651e9`, 2/2 passes per recipe)

| Recipe | Pass | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Wired (`start -> peak`) | Peak RSS | `dSwapout` (pages) | Samples |
| --- | :---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `lfm3-1.7b.llama.cpp.128k.qad-q4-0-b12843-m2air.json` | 1 | `sha256:19b105ed5b1eb367` | 69.2 | 444 | 91,882 | 1.36 -> 3.69 GiB | 2.07 GiB | 0 | 70 |
| `lfm3-1.7b.llama.cpp.128k.qad-q4-0-b12843-m2air.json` | 2 | `sha256:4b1a8ccd0f52bc68` | 67.2 | 414 | 91,882 | 1.27 -> 3.77 GiB | 2.08 GiB | 0 | 62 |
| `bonsai-2-9b.llama.cpp.64k.q2-0-64k-b12843-m2air.json` | 1 | `sha256:fe5efd9454e5742a` | 17.2 | 102 | 52,583 | 1.29 -> 4.67 GiB | 3.34 GiB | 0 | 146 |
| `bonsai-2-9b.llama.cpp.64k.q2-0-64k-b12843-m2air.json` | 2 | `sha256:58492a5a27655020` | 16.8 | 102 | 52,583 | 1.23 -> 4.71 GiB | 3.19 GiB | 0 | 164 |
| `lfm2.5-8b-a1b.llama.cpp.32k.q4-0-32k-b12843-m2air.json` | 1 | `sha256:52969cdfc59bd528` | 73.3 | 439 | 22,241 | 1.30 -> 6.09 GiB | 4.64 GiB | 0 | 18 |
| `lfm2.5-8b-a1b.llama.cpp.32k.q4-0-32k-b12843-m2air.json` | 2 | `sha256:877e315d1f3eaa30` | 71.7 | 432 | 22,241 | 1.29 -> 6.17 GiB | 0.83 GiB | 16,505 | 19 |
| `lfm3-vl-2b.llama.cpp.125k.qad-q4-0-b12843-m2air.json` | 1 | `sha256:7b2112899e05a163` | 69.3 | 388 | 89,702 | 1.53 -> 3.91 GiB | 1.97 GiB | 2,504 | 103 |
| `lfm3-vl-2b.llama.cpp.125k.qad-q4-0-b12843-m2air.json` | 2 | `sha256:bb207c3af24635d7` | 69.2 | 430 | 89,702 | 1.26 -> 3.66 GiB | 2.05 GiB | 0 | 139 |
| `nemotron-3.5-bolt-e4b.omlx.32k.mlx4-tq4-32k-m2air.json` | 1 | `sha256:0bdde89aaea0e1ec` | 28.6 | 319 | 25,746 | 1.42 -> 6.76 GiB | 0.70 GiB | 134,776 | 32 |
| `nemotron-3.5-bolt-e4b.omlx.32k.mlx4-tq4-32k-m2air.json` | 2 | `sha256:9a67fc332171f1f6` | 24.0 | 253 | 25,746 | 1.33 -> 6.60 GiB | 0.75 GiB | 203,968 | 35 |

*Notes on 8 GB unified-memory & fanless telemetry:*
- *On 8 GB macOS systems, system-wide `vm_stat` `dSwapout` reflects macOS paging out background OS anonymous memory to make room for Metal-wired model buffers. `LFM3-1.7B` and `Bonsai-2-9B` recorded `0` swapouts on both passes; `LFM2.5-8B-A1B` recorded `0` on pass 1 and `16,505` pages (~258 MiB) on pass 2; `Nemotron-3.5-Bolt-E4B` (`4.23 GB` MLX 4-bit weights + `0.36 GB` TQ4 KV, `6.60–6.76 GiB` peak wired) induced `134,776–203,968` OS swapout pages while holding weights Metal-wired (`28.6 / 24.0 tok/s`, and `21.3 tok/s` median across 25 turns in its 15m soak with `0` errors).*
- *`Nemotron-3.5-Bolt-E4B` pass 2 showed `-16.1%` decode drift (`28.6 -> 24.0 tok/s`) on the fanless M2 Air chassis under sustained back-to-back 25.7K prefills; `oMLX` allocates Metal buffers outside POSIX process RSS (hence `server_rss_gib` ~`0.70–0.75 GiB` while `wired_gib` tracks the true `6.60–6.76 GiB` GPU footprint).*
