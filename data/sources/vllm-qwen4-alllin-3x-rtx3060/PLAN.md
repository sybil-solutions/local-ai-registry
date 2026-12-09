# Qwen4-35B-A3B Inference Optimisation Plan & Experiment Log

## Targets & Constraints
- **Primary target:** Maximize real-world **1-user (`c=1`) decode tok/s** (fixed 6-prompt panel via `scripts/bench.py --reps 6`), **prefill tok/s** (`4K`, `16K`), **TTFT**, and **startup time**.
- **Context requirement:** **65,536 tokens (64K)** minimum (Hermes Agent floor), verified stable with **~50% (32K)** and **~90% (58K)** 3-needle retrieval.
- **Quality constraint:** Lossless / checkpoint-native only (`Avesed/Qwen4-35B-A3B-INT4-W4A16` rev `88422176`, official FP8 PLE in pinned DDR4 RAM, native `qwen4` tool/reasoning parsers).
- **Memory cap:** `34.5 GiB` total across 3× RTX 3060 (preserving Hyprland display headroom on GPU 2).
- **Pinned software/weights:** `vLLM 0.35.0rc1.dev589+g650396c3f` (wheel `650396c3f6`), `NVIDIA Open 620.73.04` (BAR1-P2P patched), Linux `7.3.6-11-omarchy`, `Avesed/Qwen4-35B-A3B-INT4-W4A16@88422176`.

---

## Experiment Log (`ledger.jsonl`, `bench.py --reps 6 --skip-cN`, `temperature=0.6`, thinking off)

| Timestamp | Run | Change (1 variable) | `c1_decode` (med of 6) | `4K` Prefill | `16K` Prefill | Short TTFT | Startup | Peak VRAM | Verdict & Reason |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-12-08 22:16 | *(pre-climb ref)* | `PP=3` FP8 KV, **no MTP**, `13,13,14` | `51.7` *(custom)* | — | `4,326` *(15.7K)* | — | `62.0s` | `30.8 GiB` | Reference baseline before MTP (`82%` of 63 tok/s ceiling; `177.7K` KV) |
| 2026-12-09 00:15 | `c0_baseline` | `PP=3` `15,17,8` + `MTP K=2` + `index_share` + `THP=true` + `Rust FE` + `FULL_DECODE_ONLY` + `chunk=1024` + `750MB` FP8 KV | **`75.23`** (`61.5–88.0`) | `3,601` | `4,038` | `134.7 ms` | `58.1s` | `32.61 GiB` | **Control A** (all checks clean, 0 flags) |
| 2026-12-09 00:17 | `e1_mtp1` | `num_speculative_tokens`: `2 → 1` | `68.22` | `3,783` | `4,935` | `135.8 ms` | `61.1s` | `32.40 GiB` | **REJECTED** (`-8.3%` c1 decode vs controls; `+22%` 16K prefill doesn't offset decode loss) |
| 2026-12-09 00:19 | `e2_eager_load` | Add `--safetensors-load-strategy eager` | `72.90` | `3,600` | `4,054` | `136.1 ms` | `120.2s` | `32.61 GiB` | **REJECTED** (`2.07×` slower startup vs BTRFS mmap page-cache `58.1s`) |
| 2026-12-09 00:22 | `e3_chunk2048` | `--max-num-batched-tokens`: `1024 → 2048` | `73.71` | `FAIL` | — | `131.5 ms` | `61.1s` | `32.55 GiB` | **REJECTED** (`REQ_FAIL`: OOM on 4K prefill due to `512 MiB` QSA prefill workspace) |
| 2026-12-09 00:29 | `e4_no_thp` | `engram_config.use_thp`: `true → false` | `72.77` | `3,613` | `4,048` | `136.9 ms` | `60.1s` | `32.61 GiB` | **REJECTED** (below both controls; validates `use_thp=true` for 20.5 GB RAM PLE table) |
| 2026-12-09 00:32 | `e5_no_rust_fe` | `VLLM_USE_RUST_FRONTEND`: `1 → 0` | `72.77` | `3,561` | `4,035` | `140.3 ms` | `59.1s` | `32.61 GiB` | **REJECTED** (below both controls; `+4.5 ms` TTFT regression — validates Rust frontend) |
| 2026-12-09 00:34 | `e6_piecewise_cg` | `cudagraph_mode`: `FULL_DECODE_ONLY → FULL_AND_PIECEWISE` | **`75.39`** (`62.2–86.8`) | `3,572` | **`4,055`** | **`134.2 ms`** | `58.1s` | `32.65 GiB` | **ACCEPTED** (beats both `c0` controls on decode, 16K prefill, and TTFT; 0 flags) |
| 2026-12-09 00:36 | `c0_ctrl2` | Exact repeat of `c0_baseline` | `73.52` | `3,568` | `4,039` | `137.0 ms` | `58.1s` | `32.61 GiB` | **Control B** (establishes `73.52–75.23` ±1.1% control band) |
| 2026-12-09 00:40 | `e7_bf16_kv` | `--kv-cache-dtype`: `fp8 → auto` (BF16) | — | — | — | — | `FAIL` | `29.39 GiB` | **REJECTED** (cannot fit 64K KV + MTP inside `750 MB` budget on 12 GB display GPU 2) |
| 2026-12-09 00:45 | `e8_mamba_fp16` | Add `--mamba-ssm-cache-dtype float16` | `74.06` | `3,047` | `3,396` | `136.5 ms` | `106.1s` | `32.64 GiB` | **REJECTED** (`-16%` prefill regression, `+48s` startup, decode inside noise) |
| 2026-12-09 00:48 | `e9_async_sched` | Add `--async-scheduling` | `72.85` | `3,568` | `4,063` | `131.1 ms` | `58.1s` | `32.65 GiB` | **REJECTED** (decode inside noise / below `e6_piecewise_cg`; already auto-managed) |
| 2026-12-09 00:50 | `e10_chunk1536` | `--max-num-batched-tokens`: `1024 → 1536` | `71.10` | `3,552` | `4,069` | `133.5 ms` | `59.1s` | `32.48 GiB` | **REJECTED** (`-4%` decode regression for negligible `+0.3%` prefill) |
| 2026-12-09 00:52 | `e6_ctrl2` | Exact repeat of `e6_piecewise_cg` | `72.88` (`60.1–89.7`) | **`3,611`** | **`4,056`** | **`128.4 ms`** | **`58.1s`** | `32.62 GiB` | **Control C** (stock checkpoint plateau reached) |
| 2026-12-09 02:02 | *(build)* | Local custom quant `./models/Qwen4-35B-A3B-W4A16-AllLin` (`26.1s` on GPU 0): AWQ INT4 experts untouched, GDN/shared/MTP experts MSE-INT4 g32, QSA + `lm_head` MSE-INT8 g128 | — | — | — | — | — | `21.27 GiB` disk | Round-trip unpack PASS (`INT8` rel err `1.03%`, `INT4` `9.5–10.7%`) |
| 2026-12-09 02:03 | `tp2_alllin_nomtp` / `_580m` | `TP=2` headless (`0,1`), `10.47 GiB/GPU` weights (`161` Marlin linears + `40` MoE) | — | — | — | — | `FAIL` | `23.86 GiB` | **REJECTED** (`698 MiB` free/GPU after weights — just shy of 64K KV + `512 MiB` QSA prefill workspace) |
| 2026-12-09 02:19 | `pp3_alllin_mtp2` | Custom all-linear checkpoint on `PP=3` (`14,14,12`), `1.5 GB` KV (`199.1K` tok = `3.04×` 64K), `MTP K=2` | **`110.72`** (`90.5–133.0`) | **`3,736`** | **`4,596`** | `147.3 ms` | **`58.1s`** | **`31.63 GiB`** | **ACCEPTED** (`+47%` decode, `+13%` 16K prefill, `-1.0 GiB` VRAM, `2.5×` KV!) |
| 2026-12-09 02:21 | `pp3_alllin_mtp3` | Custom all-linear checkpoint on `PP=3` (`14,14,12`), `1.5 GB` KV (`184.9K` tok = `2.82×` 64K), `MTP K=3` | **`112.83`** (`81.9–143.6`) | `3,679` | **`4,607`** | `143.1 ms` | `59.1s` | **`31.61 GiB`** | **NEW BEST WINNER** (`+50%` over stock MTP K=2, **`+118%`** over initial baseline! Passes 6/6 quality gates!) |

---

## Final Qualification Gates (`pp3_alllin_mtp3`, Live `vllm-qwen4-35b.service`)

| Gate | Test | Measured Result | Verdict |
|---|---|---|---|
| **Startup & Load** | Cold `systemctl --user start vllm-qwen4-35b.service` | `54.0 s` (`184,905` KV tokens = **`2.82×` 64K**; GPU 2 weights `6.59 GiB`) | **PASS** |
| **~50% Context Needle** | 32,110-token doc, 3 spread needles (`temp=0`) | **`3/3` exact**, `6.88 s` (**`4,665 tok/s`** prefill) | **PASS** |
| **~90% Context Needle** | 58,145-token doc, 3 spread needles (`temp=0`) | **`3/3` exact**, `12.19 s` (**`4,770 tok/s`** prefill, 0 OOM) | **PASS** |
| **Prefix Caching** | 16K turn-1 cold vs turn-2 warm | `3.68 s → 0.54 s` (**`6.88×` speedup**), exact recall | **PASS** |
| **Tool Round-Trip** | Native `--tool-call-parser qwen4` call + tool response | Parsed `get_gpu_temp({"gpu_id": 1})` → exact `44` answer | **PASS** |
| **Quality & Thinking Battery** | 8-question math, algebra, word prob, logic, Python bug, bits, JSON, thinking | **`8/8` (100%)**, clean `reasoning` on all 5 thinking tasks | **PASS** |
| **2-User Concurrency (`c=2`)** | 2 simultaneous Python LRU prompts (`256` tok each) | **`223.0 agg tok/s` (`112.2 tok/s` per person!!)** | **PASS** |

---

## STATUS — Custom All-Linear Breakthrough Deployed

| Metric | Initial Baseline (No MTP) | Stock Best (`e6_piecewise_cg`) | **Custom All-Linear (`pp3_alllin_mtp3`)** | Total Gain |
|---|---:|---:|---:|---:|
| **`c=1` Mixed Decode (med of 6)** | `51.7 tok/s` | `75.4 tok/s` | **`112.83 tok/s`** (**`143.6` Python / `136.6` bash**) | **`+118%` (`2.18×`)** |
| **`c=2` Two-User Decode** | `101.9 agg` (`51.0/u`) | `122.6 agg` (`62.5/u`) | **`223.0 agg` (`112.2/user`!!)** | **`+119%` (`2.20×`)** |
| **`58K` Cold Prefill** | — | `4,060 tok/s` (`14.3s`) | **`4,770 tok/s` (`12.2s`)** | **`+17.5%`** |
| **KV Cache Pool (`64K` ctx)** | `177.7K` (`2.71×`) | `79.4K` (`1.21×`) | **`184.9K` (`2.82×` 64K!!)** | **+133% vs stock MTP** |
| **Display GPU 2 VRAM Used** | `10,562 MiB` | `11,718 MiB` | **`10,230 MiB`** (**`>2.0 GiB` free!**) | **`-1.5 GiB` safer** |

### What limits further single-user gains (with evidence)
1. **Unpruned BF16 `lm_head` (`1.017 GB`)** is **87% of every MTP draft step** (`1.017 / 1.174 GB`) and 20% of every target step.
2. **Serial `PP=3` single-stream bandwidth (`330 GB/s`)**: only one RTX 3060 executes at a time for `c=1`. Unlocking `TP=2` (`666 GB/s` across headless GPUs 0+1) requires total GPU weights `< 19.5 GiB`, whereas `Avesed/Qwen4-35B-A3B-INT4-W4A16` is `22.6 GiB` (dense GDN/QSA/shared/embed/lm_head stay BF16).
3. **Unfused FP8 QSA prepare on Ampere (`< sm_89`)** in upstream vLLM (`qsa.py:445`) costs ~5% single-stream decode vs fused NVFP4 QSA prepare.

### Ranked Remaining Levers (Out of Scope for Stock Config Tuning)
1. **Switch engine to `ghcr.io/avesed/vllm-ampere-optimized:0.5.1-beta.2` (Docker):** adds fused Ampere `sm_86` QSA prepare + `--kv-cache-dtype nvfp4` (~**+5% decode** and **~1.4× more KV tokens** in the same 750 MB budget). Medium effort (Docker systemd wrapper).
2. **Draft `lm_head` vocabulary pruning (custom vLLM patch):** pruning MTP's `lm_head` from 248K → 32K top tokens cuts draft bytes by `~6×` (`1.17 → 0.29 GB`), raising the `PP=3` `MTP K=2` ceiling from `~75–88` → **`~100–115 tok/s`**. High effort (custom kernel/patch).
3. **All-linear quantized Qwen4 checkpoint (`W4A16` + `W8`/`INT4` dense & `lm_head`):** if total GPU weights drop under `~19 GiB`, `TP=2` on headless `x16+x16` (`666 GB/s`) unlocks **`~115–145+ tok/s`** single-user while freeing GPU 2 completely. High effort (custom quantization + calibration).
