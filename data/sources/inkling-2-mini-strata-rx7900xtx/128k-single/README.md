# Inkling-2-Mini SQ-20 on one RX 7900 XTX (gfx1100), 128K context, one slot

Strata's native `.strata` SQ-20 pack of Thinking Machines' Inkling-2-Mini (24-layer looped MoE, 128 experts,
top-8) on one 24 GB RX 7900 XTX, served by Strata's Inkling engine **0.1.73** (`strata-inkling`,
component `inkling2`, `linux-x86_64-hip-rx7900`): **one slot, 128K context, fp16 KV, DFlash 2 drafter,
GPU vision reader, all 3,072 experts (14.62 GiB) in VRAM**. No quality trades are active — the SQ-20 pack is
Strata's bit-exact lossless re-encode of the original quantized weights (KLD 0), the K/V cache is fp16, and
the drafter's proposals are verified by the exact model.

## Numbers

**Registry lab gates** (the proof in the recipe; `lab/lab.py try … --on endpoint`, run
`lab-run.json` (in this folder; `lab-try.log` beside it)):
all six gates pass — load, chat, reasoning, tools round trip, context (a code planted at ~85 % of 131,072
tokens found exactly), speed. The gate run measured **88.5 tok/s decode** over its 30 s window and
**1,834 tok/s prefill** on the 85 %-context prompt.

**Hill-climb harness** (the skill's `bench.py`: fixed 6 × 512-token prompt panel, T=0, server usage tokens,
median of ≥6 runs, controls interleaved; run-to-run drift on this box is ±0.5 %):

| metric | auto-fit (3 slots, fp8 KV) | **this launch** | |
|---|---:|---:|---|
| c1 decode, short | 107.2 tok/s | **111.2 tok/s** | +3.8 % |
| c1 decode, with MCLK 1400 (optional, not in this launch) | – | **113.1 tok/s** | +1.7 % |
| prefill 4K cold | 2,564 tok/s | **2,686 tok/s** | +4.7 % |
| prefill 32K cold | 2,526 tok/s | **2,707 tok/s** | +7.2 % |
| prefill 125,008-token prompt | – | **1,778 tok/s**, TTFT 70.3 s | – |
| decode after a 125,008-token prompt | – | **59.1 tok/s**, needle 3/3 | – |

Long-context retrieval: needles at 66,477 / 109,368 / 125,008 tokens (50 %, 83 %, 95 % of the window) all
answered **3/3 exactly**. Gate and hill-climb numbers are not comparable: the gate counts a 30 s essay
window with thinking on, the hill-climb counts the fixed greedy panel.

## What the gains were (and what is not transferable from Qwen4)

The engine's auto-fit opens three slots and is then forced to fp8 KV (fp16 does not fit next to the experts);
on gfx1100 there is no native fp8 dot, so fp8 KV loses 18–24 % decode and ≥13 % prefill (community #7032 and
our own A/B). **`--parallel 1` with an explicit `--kv fp16`** is the launch: +3.8 % decode, +4.7–7.2 % prefill.
The DFlash 2 drafter is on (it measures 1.26× over `--draft off` on this placement). Everything else tried was
neutral or worse and is listed in `PLAN.md`: prefill chunk sizes 2K/4K/16K, vision off, `STRATA_INK_DFLASH2_GRAPH`,
`DFLASH2_RATIO` 3/6, `DFLASH2_HEAD_BLOCKS` 384/192, `STRATA_HIP_MOE_I8=1` (prefill −48 %),
`STRATA_HIP_PROMPT_F16=1`, and — rejected for the owner's no-quality-loss requirement — `--turbo`
(+7.3 % decode, KL ≈ 1e-3) and `--turbo-max` (+4.6 %, KL 1.3–2.6e-2).

Ceilings from measured hardware (read bandwidth 938.6 GB/s, fp16 GEMM 73.4 TFLOPS): decode ≈157 tok/s
(short) and ≈99 tok/s at 109K context; prefill ≈3,400 tok/s. Reached: **71 % / 68 % / 79 %**. The Qwen4
hipBLASLt tuning-table lever does not transfer: the Inkling engine has no tuning-table loader (it exposes only
`STRATA_HIPBLASLT`, `_MIN_M`, `_MOE_MIN_B`, and `STRATA_HIPBLASLT=0` is neutral), and prefill is already near
its practical compute ceiling. Community data (#7032, #7358) confirms fp16 KV and the drafter decision on
gfx1100; the auto expert placement this engine uses already keeps every expert in VRAM (14.62 GiB), so the
placement win reported there does not apply.

## Host state used

ROCm 10.x, kernel 7.2.15; LACT host profile applied by the process rule `strata-inkling`: power cap 320 W,
−160 mV voltage offset, MCLK 1300. The launch's numbers include that profile; MCLK 1400 is optional and not
part of the launch. The launcher stays at 128K: a 256K prefill crash on gfx1100 is open upstream
(Niko1221/Strata #6835).

## Prefill chunk batching (explored, not adopted)

The HIP prefill runs 512-row steps by default; the engine's MoE kernels then see only ~32 rows per expert
(128 experts, top-8) and run at ~17 % of the measured FP16 peak. `--chunk` raises the prefill batch:
prefill 4K/32K went 2,686/2,707 -> 3,712/3,524 (chunk 2048) and 3,957/3,661 tok/s (chunk 4096), a cold
125K prompt 1,778 -> 2,094 tok/s (+18 %), decode unchanged. It is **not** bit-exact at long context: the
10-prompt panel and the 66K/111K/125K/128K needles stay identical, but a long greedy generation that counts
matches at 94.8K gives "200" (correct) at chunk 512 and "100" at chunk 1024/4096, and chunk 4096 was not
reproducible across runs. Under this recipe's no-quality-change rule the launch keeps the default 512;
`moe-kernel-notes.md` has the full profile, the numbers and the tried-and-rejected kernel variant
(`moe-kernel-smallm-attempt.diff`). Chunk 6144 returned a corrupt answer and 8192 hit a scratch OOM at 125K.

## Files

`PLAN.md` (every experiment, arms and verdicts), `THEORY.md` (ceilings from measured hardware),
`ledger.jsonl` (26 harness runs), `best-config.json`, `inkling-settings.txt` (the engine's Inkling/HIP
settings extracted from the Control register). Pins: engine 0.1.73 (release 0.2.25 5fc48465d8f7), packs
`strata-engine/Inkling-2-Mini-Strata@5623ceb47d7a01db827460ce1c23e7818a75661b`, DFlash 2 drafter
`strata-engine/Inkling-2-Mini-DFlash2@04ecd36faef74e696f0a7b6b3c119264442a6234`.
