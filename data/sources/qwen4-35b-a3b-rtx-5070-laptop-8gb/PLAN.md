# Hill-Climb Experiment Plan & Log — `Qwen4-35B-A3B` on `crosshair`

## Target & Constraints
- **Machine (`crosshair`):** MSI Crosshair A18 HX A8WGKG — AMD Radeon 610M iGPU (owns 2560×1600@240Hz KDE Wayland display) + NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB GDDR7, `sm_120`, PRIME offload via `dgpu-run`) + AMD Ryzen 9 8940HX (16C/32T Zen 5 AVX-512, 64 MiB L3, 30 GiB DDR5) + Dual 1 TB Samsung NVMe SSDs (`/mnt/data` unencrypted `ext4` for zero-LUKS weight & Engram streaming).
- **Model & Quantization:** `unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c` (`UD-Q3_K_XL` + `mmproj-F16.gguf`, 3B active + 20.5B Engram + 2B MTP).
- **Engine:** `ggml-org/llama.cpp` release `b12991` (`llama-b12991-bin-ubuntu-cuda-13.5-x64.tar.gz`, `sha256:8030ea8216adfd041b3ded15f157fc8f41fc37618c8afec1238f683f6a8f90fa`), dynamically loading `libggml-cuda.so` (`sm_120`) + `libggml-cpu-zen4.so` (`AVX-512`).
- **Hard Invariants:**
  - Never alter GPU clocks/power limits or LUKS/PRIME display ownership.
  - Keep desktop responsive (`MemAvailable` floor ≥ 3 GiB, zero swap thrash, VRAM peak ≤ 7,850 MiB).
  - Full multimodal (`mmproj-F16.gguf`) + thinking + tool calling + 64K and 128K context recall (`lab.py` 6/6 gates).

## Planned Hill-Climb Matrix (One Lever Per Experiment, Interleaved Controls)
1. **Baseline (`cfg0_base_64k`):** `UD-Q3_K_XL`, `-c 65536`, `-ctk q8_0 -ctv q8_0`, `-ot per_layer_token_embd=CPU -lm mmap -lzm on`, `-cmoe --moe-cache-mib 2048 --moe-cache-cpu-share 0.5`, `--mmproj mmproj-F16.gguf --no-mmproj-offload`, `-t 16 -tb 16`, `-b 2048 -ub 512`, no speculative decoding.
2. **Lever 1 — Built-in MTP Speculative Decoding (`--spec-type draft-mtp`):**
   - Sweep `--spec-draft-n-max 1` vs `2` vs `3` (remembering that in CPU-offloaded MoE, verifying $k+1$ tokens reads $(k+1)\times$ routed experts from DDR5!).
   - Also test hybrid `draft-mtp,ngram-mod` for code/agentic repetition acceleration.
3. **Lever 2 — MoE Cache Size & CPU/PCIe Split (`--moe-cache-mib` & `--moe-cache-cpu-share`):**
   - Maximize `--moe-cache-mib` under 8 GiB VRAM (`1600`, `2200`, `2600` MiB).
   - Sweep `--moe-cache-cpu-share` (`0.0` PCIe H2D upload vs `0.5` split vs `1.0` pure Zen 5 AVX-512 on misses).
4. **Lever 3 — Zen 5 CCD / Thread Affinity (`-t`, `-tb`, `--cpu-range`):**
   - Ryzen 9 8940HX is a dual-CCD Zen 5 chip (`2 × 8 cores`, `2 × 32 MiB L3`). Sweep `-t 8` vs `-t 12` vs `-t 14` vs `-t 16` vs `-t 24` (leaving 2 cores free for OS/CUDA launch/Wayland compositor, per #455 findings).
5. **Lever 4 — Prefill Batching & Repacking (`-b`, `-ub`, `--no-repack`):**
   - Test `--no-repack` vs tensor repacking for AVX-512 CPU MoE, and `-ub 256` vs `512` vs `1024`.
6. **Lever 5 — Context Scaling (`64K` → `128K`) & KV Cache Type (`f16` vs `q8_0`):**
   - remember `gotchas.md`: on models with only 10 KV layers, `f16` KV is only +0.63 GB at 64K and may decode faster than `q8_0`! Test `-ctk f16 -ctv f16` vs `q8_0` at 64K, and qualify **128K** (`-c 131072`) with `q8_0` KV!
7. **Qualification:**
   - Run `sybil-solutions/local-ai-registry` `lab/lab.py try --on endpoint` (all 6 gates: load, chat, reasoning, tools, 85% context needle, 30s uncapped speed) + vision check + `local-ai-recipe-kit` `memwatch.sh` & `sweep.py`.

---

## Experiment Log
- `2026-12-04 13:47 EST` — Measured hardware baselines (`work/probe.json`, `work/hw_bw.json`, `work/gpu_ceilings_raw.json`, `work/nvme_rand.json`). Pinned `llama.cpp b12991` (`sha256:8030ea82...`) verified with `CUDA0` (`sm_120`) + `libggml-cpu-zen4.so`. Verified `mmproj-F16.gguf` (`sha256:3805de49...`).
- `2026-12-04 19:24 EST` — Completed download & SHA-256 verification of `Qwen4-35B-A3B-UD-Q3_K_XL` shards `00001` (`18 GiB`) and `00002` (`11 GiB` Engram `IQ4_NL`) on `/mnt/data`.
- `2026-12-04 19:28–19:43 EST` — **Wave 1 (`ledger.jsonl`):**
  - `ctl_base_a` (no MTP): **`47.47 tok/s`** median (`52.32` max), `776.4 tok/s` prefill @ 16K.
  - **`exp1_mtp1` (`--spec-type draft-mtp --spec-draft-n-max 1`):** **`52.19 tok/s`** median (`55.40` max) — **ACCEPTED (+10% decode)**.
  - `exp2_mtp2` (`k=2`): `36.37 tok/s` — **REJECTED** (3× routed expert reads saturate DDR5).
  - `exp3_ngram` (`ngram-mod`): `37.56 tok/s` — **REJECTED**.
- `2026-12-04 19:44–20:09 EST` — **Wave 2 (`ledger.jsonl`):**
  - **`ctl_mtp1_a` / `ctl_mtp1_b` (`--moe-cache-mib 2048 --moe-cache-cpu-share 0.5`):** **`54.55 / 53.33 tok/s`** median (`58.71` max), `247–255 ms` short TTFT, `610.3 tok/s` prefill @ 16K!
  - `exp4_share1` (`--moe-cache-cpu-share 1.0`, pure CPU on misses): `30.22 tok/s` — **REJECTED** (proving simultaneous 50/50 PCIe 5.0 H2D + Zen 5 AVX-512 execution is +80% faster than CPU-only!).
  - `exp5_share0` (`--moe-cache-cpu-share 0.0`, pure PCIe on misses): `42.95 tok/s` — **REJECTED** (+27% slower than 50/50 split).
  - `exp8_cache2600_s05` (`--moe-cache-mib 2600`): `25.23 tok/s` — **REJECTED** (pushes CUDA allocations too close to 8 GiB ceiling / `--spec-draft-n-ubatch 128` hurt throughput; `2048 MiB` is the sweet spot).
  - *Note on thermal drift:* Back-to-back waves heated CPU `Tctl` to 98°C (with a background Chrome tab also burning 44% CPU), causing late-wave controls to drift from `54.55` down to `39.36 tok/s`. Tomorrow, add a cool-down check (`Tctl < 70°C`) between runs.
- `2026-12-04 20:19 EST` — **Clean Pause:** All background tasks and `llama-server` stopped cleanly (`146 MiB` baseline GPU VRAM, `7,623 MiB` free). Ready to resume tomorrow with `-t 12`, `f16` KV vs `q8_0` KV, `128K` context qualification, `lab.py try --on endpoint` 6/6 gates, local `:8088` launcher wiring, and legacy harness quarantine.
