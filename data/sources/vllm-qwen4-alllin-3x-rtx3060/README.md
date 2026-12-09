# Qwen4-35B-A3B on 3× RTX 3060 12 GB (`PP=3`, vLLM) — Hill-Climb Results

Single-user (`c=1`) inference optimization of **Qwen4-35B-A3B** on **3× NVIDIA GeForce RTX 3060 12 GB LHR (`sm_86`, Ampere)** with BAR1-P2P unlocked, using `vLLM` nightly and the `inference-optimisation` skill methodology (`scripts/ceiling.py`, `scripts/bench.py`, `scripts/queue.sh`).

## Summary

| | |
|---|---|
| **Hardware** | 3× NVIDIA GeForce RTX 3060 12 GB LHR (`sm_86`, 170 W TDP, stock clocks; GPU 2 drives Hyprland display), Intel Core i9-7900X (10C/20T, 44 PCIe 3.0 lanes), 125 GiB quad-channel DDR4, NVIDIA Open `620.73.04` (BAR1-P2P `3×3 OK`), Linux `7.3.6-11-omarchy`. Measured D2D copy BW: `332.9 / 332.9 / 324.5 GB/s` (`330.0 GB/s` effective `PP=3` `c=1`); measured BF16 `8192³` GEMM: `26.8 / 27.2 / 27.0 TFLOPS` (`81.0 TFLOPS` aggregate). |
| **Weights** | Source: `Avesed/Qwen4-35B-A3B-INT4-W4A16@884221765326a0002c6137dab4b945c0fe9fc539` (10,240 AWQ INT4 g32 routed MoE experts + 20.5 GB FP8 PLE in pinned THP host RAM). Tuned: keeps all 10,240 routed experts and FP8 PLE shards 100% byte-identical while MSE-quantizing dense GDN/shared/MTP experts to INT4 g32 and QSA attention + `lm_head` to INT8 g128 (`serve_qwen4_alllin.py`, deterministic ~26 s build on GPU 0). |
| **Engine** | `vLLM 0.35.0rc1.dev589+g650396c3f` (`650396c3f6a5680ebe20f9eee1a154050ea76f19`, native `Qwen4MoeForConditionalGeneration` + `--tool-call-parser qwen4` + `--reasoning-parser qwen4`), `PP=3` (`CUDA_VISIBLE_DEVICES=0,2,1`, `VLLM_PP_LAYER_PARTITION=14,14,12`), `--dtype bfloat16`, `--kv-cache-dtype fp8`, `FULL_AND_PIECEWISE` CUDA graphs (`[1, 2, 4]`), `VLLM_USE_RUST_FRONTEND=1`, THP Engram offload. |
| **Method** | One variable per run with interleaved controls (`c0_baseline`, `c0_ctrl2`, `e6_ctrl2`), `34.5 GiB` total VRAM watchdog cap, fixed AC power / clocks. Decode = median of 6 prompts (`T=0.6`, thinking off, server `usage` token counts); cold prefill at 4K/16K. Separate qualification runs and official `local-ai-registry` `lab.py` 6-gate validation (thinking on, `T=0.8`). |

## Before → After (Hill-Climb Harness, `bench.py`, `c=1`, thinking off)

| Metric | Stock `PP=3` Baseline (`MTP K=2`) | Tuned All-Linear `PP=3` (`MTP K=3`) | Change |
|---|---:|---:|---:|
| Decode, 1 user (median of 6) | 75.23 tok/s (controls: 73.52 / 72.88) | **112.83 tok/s** | **+50.0%** |
| Decode, Python / Bash prompts | 86.22 / 88.04 tok/s | **143.62 / 136.62 tok/s** | **+66.6% / +55.2%** |
| Cold prefill 4K (`2,810` tok) | 3,601.0 tok/s | **3,678.6 tok/s** | +2.2% |
| Cold prefill 16K (`10,856` tok) | 4,038.3 tok/s | **4,606.5 tok/s** | **+14.1%** |
| FP8 QSA KV pool | ~115K tokens (`1.0 GB`) | **184,905 tokens (`1.5 GB`)** | **+60%** |
| Peak VRAM (3× 12 GB total) | 32.61 GiB | **31.61 GiB** (`>1.6 GiB` free on display GPU) | **−1.00 GiB** |
| Cold startup | 58.1 s | **59.1 s** | +1.0 s |

*(For reference, initial pre-MTP `PP=3` decode was `51.7 tok/s`, making total single-user decode gain **+118% (`2.18×`)**.)*

## Official Local AI Registry Lab Gates (`lab/lab.py`, 128K single-user, thinking ON)

Run against the exact same tuned config extended to `--max-model-len 131072 --max-num-seqs 1` (`cudagraph_capture_sizes: [1, 2, 4]`):

- **Gates:** `load chat reasoning tools context speed` — **6/6 PASS**
- **Context gate (`106,264` prompt tokens, 85% of 128K):** exact needle `58213` in **`23.6 s`** (**`4,503 tok/s`** cold prefill)
- **Speed gate (600-word creative prose, `T=0.8`, thinking ON, tokenizer-counted):** **`85.7 tok/s`** (`1,295` tokens in `15.1 s`)
- **Measured `MemAvailable` drop:** `24.0 GB` (host RAM requirement declared as `27.0 GB`)
- **Additional qualification gates (`qualify_alllin_results.json`):** 32K needle `3/3` (`4,665 tok/s`), 58K needle `3/3` (`4,770 tok/s`), 16K prefix cache reuse `6.88×` (`3.68 s → 0.54 s`), native `qwen4` tool round-trip PASS, 8-question reasoning/math/code/logic/JSON battery **8/8 PASS**.

## Why the Ceiling Math Was Decisive

From `THEORY.md`: on the stock checkpoint, dense BF16 layers (`3.62 GB`) + BF16 `lm_head` (`1.017 GB`) accounted for **`4.63 GB` of the `5.20 GB/tok` target step**, and `lm_head` alone was **87% of every MTP draft step** (`1.017 / 1.174 GB`). Ten runtime-flag A/B runs on the stock checkpoint stayed within ±2% of the `~75 tok/s` physical ceiling. Quantizing those dense layers and `lm_head` cut per-step active bytes nearly in half, breaking the stock ceiling on the exact same `330 GB/s` `PP=3` bus.

## Negative Results & Gotchas

- `MTP K=1` on stock: regressed decode (`68.22` vs `75.23 tok/s`).
- `--max-num-batched-tokens 2048`: OOM on 4K prefill due to QSA's ~512 MiB paged-prefill workspace (`1024` stayed stable past 106K).
- `BF16` KV cache: OOM at startup on 3× 12 GB.
- `--mamba-ssm-cache-dtype float16`: regressed 16K prefill −16% (`3,396` vs `4,038 tok/s`) and nearly doubled startup (`106.1 s` vs `58.1 s`).
- `TP=2` all-linear without MTP: loaded at `10.47 GiB/GPU` (`23.75 GiB` total), leaving ~`698 MiB/GPU` — too tight for 64K KV + 512 MiB QSA workspace.
- `cudagraph_capture_sizes: [1]` with `MTP K=3`: silently dropped `(1+3)=4`-token verify steps to eager execution (`85.7 → 33.5 tok/s` on the registry speed gate); `[1, 2, 4]` restores full CUDA-graphed speed.

## Files

- `THEORY.md` / `ceiling.json` — measured hardware BW/TFLOPS and exact safetensors byte breakdown
- `PLAN.md` / `ledger.jsonl` — timestamped experiment log and raw harness measurements
- `best-config.json` / `qualify_alllin_results.json` — winning hill-climb config and qualification outputs
- `serve_qwen4_alllin.py` / `launch.sh` — reproducible deterministic quantizer (~26 s) and server launcher
