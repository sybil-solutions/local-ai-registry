# Community benchmark: MI50 32 GB (gfx906) / Qwen4-35B-A3B UD-Q4_K_XL and Q8_0 / self-built Strata 0.2.27 q4_lite engine

Measured on 2026-12-05 with `tools/strata_bench.py`-style natural-stop requests (the sybil
`inference-optimisation` harness: no `max_tokens`, `finish_reason=stop` and server usage required,
6 reps, median, one change per arm) against a running Strata server on one card.

## Hardware and software

- GPU and VRAM: AMD Instinct MI50 32 GB (Vega 20, gfx906, wave64, 31.98 GiB usable), 140 W power cap,
  junction 70-85 C under load; a Radeon RX 5700 XT sits in the same box as the display card (HIP device 0)
  and is hidden from the engine (`gpu: [1]`).
- CPU: AMD Ryzen 5 5600X (6 cores / 12 threads, AVX2+FMA+F16C, no AVX-512); 62.7 GiB RAM.
- OS: Arch/Omarchy, kernel 7.3.6. System ROCm is a 10.2 runtime without gfx906 libraries; build and
  runtime use the community image `mixa3607/rocm-gfx906:7.14-complete` (ROCm 7.14, rocBLAS with gfx906
  Tensile kernels), extracted to a local prefix.
- Strata: project 0.2.27 (commit f73230dbdb1834a02c9aca7eb00b7eb1f5c150a0), engine built from source for
  gfx906 with `-DSTRATA_HIP_GFX906=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON` and four
  guards (issue #7787: the inkling2 gfx906 guard and the peer_experts p2p guard; `cudaErrorInvalidValue`
  and a `__forceinline__` fallback in the hip_compat shim) plus the #8089 fp8-KV opt-out
  (`-DSTRATA_NO_KV_FP8=ON`, neutral on gfx906). Binary: `strata` 0.1.74.2, 27 MB, families: `qwen4exp`.

## Model and configuration

- Model: Qwen4-35B-A3B, Unsloth GGUF `unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c`,
  UD-Q4_K_XL (2 shards) and Q8_0 (2 shards). Trunk view via `qwen4_split_gguf.py` (40 layers, MTP block
  dropped), native-expert pack via `iq_pack.py --compat-bf16`, uniform 40x256 expert profile,
  MTP drafter via `mtp_qwen4_rt.py` from `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`.
- Context 32768 (optimisation runs) / 131072 (registry recipe), parallel slots 1, KV int8, thinking off
  for the hill-climb numbers, natural stops.

## Results

All numbers from the sybil `inference-optimisation` harness (natural stops, server usage, thinking off,
6 reps, median), one card, one request at a time, 140 W.

### Q8_0, 128K context recipe (MTP spec 2, tuned build) - round 2, final

| Stage | Result | Notes |
|---|---:|---|
| hill-climb probe (10 reps, short natural stops) | **82.6 tok/s** | interleaved controls 80.5 / 80.8; Reproduktionen 82.1–83.6 |
| official 128K bench, c1 (6 reps) | **79.3 tok/s** (86.4/80.9/71.4/77.1/83.9/77.6) | two reproductions 79.07 / 79.29 |
| `strata_bench.py --long` short chat | 76.2 tok/s (46.4-87.9), TTFT 0.47 s | 9 runs |
| `strata_bench.py --long` 4K / 16K / 32K prompts | 785.8 / 771.6 / 752.5 tok/s | 3 runs each |
| `strata_bench.py --long` agent session | 76.7 tok/s (64.2-83.4), cache hit 71.3 % | 15 turns |
| registry context gate (106,264 tokens) | 680 tok/s prefill, code found in 156.4 s | lab run |
| concurrent aggregate (2 streams, 32K) | 82.9 tok/s | round 1 |

Round-2 changes on top of round 1: tuned build (`-march=native`, `-mllvm -amdgpu-early-inline-all=true
-mllvm -amdgpu-function-calls=false`, `-DSTRATA_NO_KV_FP8=ON`) +2.2 %, draft vocabulary `en` +1-1.5 %,
`--ple-row-cache 8388608` and `STRATA_QFUSE=1` (each ~+1.5 % as a candidate; adopted), all verified with
interleaved A/B/A controls (10 reps). The decode profile (24 ms/window, 18-19 ms GPU) shows the engine is
GPU-kernel-bound on gfx906; the practical ceiling of this engine/card is ~80-85 tok/s.

### Q4_K_XL, 32K context (all 10,240 experts in VRAM)

| Stage | Result |
|---|---:|
| short chat decode | 63.8 tok/s (74.0/63.5/64.1/63.4/67.7/62.0) |
| 4K prompt | 582 tok/s |
| 16K prompt | 734 tok/s |
| concurrent aggregate (2 streams) | 68.7 tok/s |

### Hill-climb (Q8_0, short natural-stop probe, 1 warm-up + 6 reps, medians)

| Arm | tok/s | vs control |
|---|---:|---:|
| spec 2, no MTP | 60.75 | control |
| **MTP, spec 2** | **81.86 / 82.38** | **+35 %** |
| MTP, spec 3 | 74.41 / 72.93 | +22 % |
| MTP, spec 4 | 69.06 | +14 % |
| MTP, spec 5 | 68.53 | +13 % |
| MTP spec 2, `--spec-min-p` 0.3 / 0.7 / 0.9 | 79.51 / 69.05 / 62.75 | ≤ 0 |
| MTP spec 2 + `STRATA_LFUSE=1` | 77.32 | −6 % |
| MTP spec 3 + `STRATA_HC_Q8=1` | 72.27 | −3 % |
| MTP spec 3 + `STRATA_Q4_OPT=0` | 68.91 | −7 % |
| MTP spec 3 + other env switches | 72.1-74.7 | ≤ 0 |

A/A calibration: 74.41 → 72.93 (MTP spec 3, ±2 % phase drift) and 81.86 → 82.38 (MTP spec 2, ±0.6 %).
Q4_K_XL with MTP spec 2 (proxy): 78.39 tok/s against its 66.7 probe baseline (+17.5 %).
IQ4_XS (no MTP, same pool): 68.49 tok/s against Q4_K_XL's 66.71 (+2.7 %, i.e. the IQ / gfx906 mode-7 path
does not buy a decode win on this engine for the qwen4 geometry).

Gates: with STRATA_DETERMINISTIC=1 two greedy runs are byte-identical (MTP spec 2); MTP vs no MTP differ
(speculation changes the token stream, as documented). Soak: 12 rounds and two 45-round runs of 4K+16K
prefill on the 128K config, 0 failures, 0 GPU faults, junction max 85 C, 140 W cap; the probe right after
the second 45-round run was 83.6 tok/s.

### Where the time goes

A one-token decode window costs 15-18 ms on this engine/card (measured with `STRATA_DECODE_TIMING=1`);
the bandwidth ceiling would allow ~4.4 ms. Decode is dominated by per-window cost, not bandwidth, so
speculation (more tokens per window) is the lever that pays: 88 % draft acceptance at spec 2 turned
~16.5 ms/token into ~12.2 ms/token. Encode is compute-bound and already at its ceiling.

## How this build was made

See `qwen4-night/build-recipe.md`.

## Limitations

- gfx906 is a source-only build in Strata (docs/OLDER_GPUS.md); the maintainers have no gfx906 card.
- Q4_K_XL / Q8_0 experts take the CUDA-layout kernels on gfx906 (the mode-7 native path is IQ-only), so
  these two quants do not get Strata's gfx906 expert fast path.
- One request at a time; the engine holds 7,868 (128K) to 8,906 (32K) of 10,240 expert slots in VRAM on
  Q8_0 (rest in a pinned RAM arena).
