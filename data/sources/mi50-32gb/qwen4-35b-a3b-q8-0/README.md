# Qwen4-35B-A3B on an AMD Instinct MI50 32 GB: owner-machine evidence

Evidence for `registry/recipes/amd/mi50-32gb/qwen4-35b-a3b.strata.128k.json` (engine
`strata-qwen4-35b-a3b-ud-q8-0-128k-mi50-32gb@f846da5ef125`, weights
`unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c`). Two sessions on one machine,
2026-12-05: a bring-up + first hill-climb (00:00-04:30 UTC) and a second optimisation round with a
rebuilt engine (10:15-14:00 UTC): 40+ arms with interleaved controls, an official-harness benchmark of
the winner, then the `lab/lab.py try --on endpoint` run that wrote the recipe.

## Machine

<host>: MSI X570, Ryzen 5 5600X (6C/12T, AVX2+FMA+F16C, no AVX-512), 62.7 GiB DDR4, NVMe.
**AMD Instinct MI50 32 GB** (Vega 20, gfx906, wave64, 60 CUs, 31.98 GiB usable HBM2), 140 W power cap
(LACT), junction 70-85 C under load; a Radeon RX 5700 XT is the display card (HIP device 0) and is hidden
from the engine. Omarchy/Arch, kernel 7.3.6.

## The build (why this launch is a host launch)

Strata's release feed has no gfx906 engine package (`strata update --check`: "Ask for the gfx1010 and
gfx906 build"). The engine was built from source: Strata 0.2.27 (`f73230dbdb1834a02c9aca7eb00b7eb1f5c150a0`)
with the four gfx906 guards of issues #7787/#7788 and the #8089 fp8-KV opt-out
(`gfx906-q4lite-guards.patch`), `-DSTRATA_HIP_GFX906=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON
-DSTRATA_NO_KV_FP8=ON`, plus `-mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false` and
`-march=native` (+2.2 % decode in an interleaved A/B), target `strata` (0.1.74.2). System ROCm 10.2 no
longer ships gfx906 libraries, so the build and the runs use the community image
`mixa3607/rocm-gfx906:7.14-complete`.

## The model

Qwen4-35B-A3B (40 layers, 256 experts top-8, 3B active, hybrid GDN/QSA, 1M-token native window;
`docs/QWEN4_35B.md`). Unsloth Q8_0 shards, converted to a 40-block trunk view (`qwen4_split_gguf.py`),
a native-expert pack (`iq_pack.py --compat-bf16`) and the MTP drafter (`mtp_qwen4_rt.py`, from
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`); a uniform 40x256 expert profile; the English/code draft vocabulary
(`terminal/data/draft_vocab_en.bin` -> `mtp/rt/draft_vocab.bin`, 40,525 rows instead of 248,320, +1-1.5 %).
Int8 KV, `--spec 2`, `--ple-row-cache 8388608`, `STRATA_QFUSE=1`, 128K window, one slot.

## Results

| Stage | Result |
|---|---:|
| lab gates | load, chat, reasoning, tools, context, speed - all pass |
| decode (speed gate, tokenizer, first 30 s, thinking on) | **65.9 tok/s** |
| prefill (context gate: 106,264 prompt tokens) | **680 tok/s** (156.4 s) |
| context gate | code 58213 found at 81 % of the window |
| official hill-climb bench (128K, 6 reps, thinking off) | **79.3 tok/s** decode (reproductions 79.07/79.29), 670/757 tok/s at 4K/32K |
| hill-climb probe (10 reps) | **82.6 tok/s** (interleaved controls 80.5 / 80.8; after the 45-cycle soak 83.6) |
| `strata_bench.py --long` | 76.2 chat / 76.7 agent decode, 786/772/753 tok/s at 4K/16K/32K |
| Q8_0 without MTP (baseline) | 52.1 tok/s decode, 711/750 tok/s prefill |
| Q4_K_XL (all 10,240 experts in VRAM) | 63.8 tok/s decode, 582/734 tok/s prefill |

Decode is GPU-kernel-bound on this card: a decode window costs 24 ms, 18-19 ms of it GPU time
(`STRATA_DECODE_TIMING`/`STRATA_VERIFY_PROFILE`, per-stage table in `round2/PLAN.md`), so the practical
engine ceiling is ~80-85 tok/s - the bandwidth ceiling (157-180 tok/s) assumes GEMV kernels this gfx906
build does not reach. Speculation is the big lever: MTP at K=2 (88 % draft acceptance) raises Q8_0 from
52.1 to 79-82 tok/s. Encode is compute-bound and at its practical ceiling.

## Limitations

- gfx906 is a source-only build in Strata (docs/OLDER_GPUS.md); the maintainers have no gfx906 card.
- Q4_K_XL / Q8_0 experts take the CUDA-layout kernels on gfx906 (the mode-7 native path is IQ-only); an
  IQ4_XS pack measured only +2.7 % against Q4_K_XL.
- One request at a time; 7,868 of the 10,240 expert slots are in VRAM at 128K (the rest in a pinned RAM arena,
  98-99 % cache hit).
- The K=2 MTP drafter changes the token stream slightly (speculation); the decode numbers are measured with
  it, the chat/reasoning/tools/context gates pass with it. With `STRATA_DETERMINISTIC=1` two greedy runs are
  byte-identical.

## Files

`config.json` (the final run config), `PLAN.md` + `THEORY.md` + `REPORT.md` (ceilings, ledger, all arms,
profile), `round2/` (second-round plan, community scan, lever mining), `ledger.jsonl` (official-harness
runs), `arms.jsonl` (hill-climb arms), `engine-log-excerpt.txt`, `build.log`, `thermal.log`,
`gfx906-q4lite-guards.patch`, `bench-results-README.md`.
