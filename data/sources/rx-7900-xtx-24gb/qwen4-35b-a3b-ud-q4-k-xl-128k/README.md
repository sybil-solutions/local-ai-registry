# RX 7900 XTX 24 GB: Qwen4-35B-A3B UD-Q4_K_XL at 128K with a source-built Strata engine

Evidence for `registry/recipes/amd/rx-7900-xtx-24gb/qwen4-35b-a3b.strata.128k.json`
(engine `strata-qwen4-35b-a3b-ud-q4-k-xl-128k-rx7900xtx@46df9356aded`, weights
`unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c`, card `rx-7900-xtx-24gb`).
One machine, one session (2026-12-07): a hill-climb over the serving configuration, then the
`lab/lab.py try --on endpoint` run that wrote the recipe, plus a 25-minute soak with needles at 85 % and
96 % of the window.

## Machine

AMD Ryzen 9 7900X (12 cores / 24 threads), 30.4 GB RAM, local NVMe, Omarchy (kernel 7.3.6).
One **AMD Radeon RX 7900 XTX 24 GB** (gfx1100, 25.75 GB nominal) at the stock gaming profile
(320 W board cap, −20 mV, MCLK 1300); a Radeon 610M iGPU drives the display and the XTX renders nothing.
ROCm 10.2 / HIP 7.16. Details in `machine.json`.

## Engine: a source build of Strata 0.1.75.2 with two patches

Strata's release q4_lite engine for this model is a container-style host engine; it cannot be pinned as
an image for a host launch, so the launch pins the source commit and describes the build. Two facts about
that source drove this recipe:

1. `engine/cmake/strata_geometry.cmake` compiles `STRATA_KV_FP8=1` into **every** non-default geometry,
   including q4_lite. Strata issue #8089 measures the `--kv fp8` path at 12–30 % decode on RDNA3; on this
   card the unpatched **0.1.75.1 release engine decoded at 118.7 tok/s** where this build does 146.7
   (interleaved A/B, 3 pairs). Patch 1 adds `STRATA_KV_FP8_BUILD` (default ON, built with `OFF`).
2. The Qwen4 decode/prefill speed-ups (`STRATA_Q4_OPT`, ported from alesha-pro/Strata qwen4-opt) are
   compiled into **CUDA** q4_lite builds only. Patch 2 enables them for the HIP q4_lite build too:
   **+8.3…8.8 % decode** in 3/3 interleaved pairs, and `STRATA_Q4_OPT=0` on the same binary reproduces the
   old path. It also sets `STRATA_QFUSE=1`/`STRATA_SMALL_UNR=3`; disabling QFUSE alone costs ~2 %.

Build (about 5 min on 24 threads, system ROCm 10.2 in `/opt/rocm`):

```bash
git clone --depth 1 https://github.com/Niko1221/Strata.git strata-0175 && cd strata-0175
git checkout 209be8e612f987e3f1ccb76f74e2dd16368106eb && git apply engine-patch.diff   # this folder
cmake -S engine -B build-0175-q4opt -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_KV_FP8_BUILD=OFF -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
cmake --build build-0175-q4opt -j 20 --target strata
```

The binary links the system ROCm libraries. Evidence: `engine-patch.diff` (sha256
`fba07b5889e251d62bd9756d62f14f240f9aa052b5813fd0489d525df8766f86`), `build-log-excerpt.txt`,
`engine-log-excerpt.txt`.

## Model layout and memory fit

Weights are Unsloth's UD-Q4_K_XL trunk shard 1 (24.72 GB) plus the UD-IQ3_XXS **PLE shard 2**
(11.52 GB — the per-layer n-gram table streams from NVMe; only its quant differs, and the mixture is
what makes 24 GB work) and the MTP drafter (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.01 GB), all from the
pinned revision above. Preparation with Strata's terminal tools (`qwen4_split_gguf.py`,
`iq_pack.py --compat-bf16`, `strata_tokenizer.py`, `make_profile.py`, `mtp_qwen4_rt.py`) produces:

- 40-block trunk view, `qwen4-trunk40-q4kxl.gguf` — 24.13 GB;
- native expert pack, `pack-q4kxl` — 0.78 GB;
- expert profile, 10,240 (40 layers × 256 experts) routing pairs — 80 KB;
- MTP runtime with the **shipped Latin-script draft vocabulary** (62,102 rows instead of 248,320): the
  draft head is 99.5 MiB instead of 540 MB and is read four times per verify window.

Measured while serving at 128K, int8 KV, one slot:

| | measured |
|---|---|
| VRAM (rocm-smi) | 25.47 / 25.75 GB — 99 % full by design (`--vram-reserve-mib 512`) |
| expert cache | **8,300 of 10,240** slots resident (14.86 GiB), 97–99 % decode hits, rest computed by an 11-worker CPU pool from a 19.92 GiB pinned RAM arena |
| KV | int8, 11.6 KiB/token ⇒ 1.45 GiB at 131,072 |
| host RAM | MemAvailable fell **22.7 GiB** from idle to serving (so `needs.host_ram_gb: 24`); no swap used |
| thermals / power | 310 W, junction 62–87 °C under mixed load |

## Lab run (writes the recipe)

`lab/lab.py try … --on endpoint` against the server started from the exact launch config, stock power
profile — **all six gates passed** in 36.6 s:

| gate | evidence |
|---|---|
| load | `/v1/models` lists `qwen4-35b-a3b` |
| chat | primary colors, `finish_reason: stop` |
| reasoning | thinking returned separately; train question answered **130** |
| tools | `get_weather("Paris")`, reply quotes the injected code `95d01a4d` |
| context | code `58213` recalled from a **106,264-token** prompt (81 % of the window), **15.4 s** ⇒ **6,900 tok/s** prefill (22.5 s / 4,723 tok/s without the GEMM table) |
| speed | 1,338 tokens in the first 9.7 s (answer ended by itself), **137.4 tok/s**, tokenizer-counted |

Full evidence: `lab/runs/rx-7900-xtx-24gb.qwen4-35b-a3b.strata-qwen4-35b-a3b-ud-q4-k-xl-128k-rx7900xtx.128k.20261207T082312.json` (the same recipe before the table: `...T063910.json`);
transcript in `lab-try.log`.

## Hill-climb behind the recipe (the numbers the setup buys)

Measured with a fixed 6-prompt panel (512 tokens each, T=0, server usage tokens, median per run, pairwise
ratios against interleaved controls — run-to-run drift of identical configs on this box is ±6–8 %, so only
interleaved ratios count):

| metric | baseline (stock Strata 0.1.73 build, stock config) | this launch | |
|---|---:|---:|---|
| decode, 1 user (panel median, 10 vs 14 runs) | 131.5 tok/s | **157.0 tok/s** | **+19 %** |
| decode, 30 s gate (lab counts it at 137.4) | 126.4 tok/s | 144.6 tok/s | +14 % |
| prefill 32K (cold unique prompt) | 3,558–3,635 tok/s | **5,575–5,929 tok/s** (with the Qwen4 table; 4,472–4,494 without) | +24…32 % |
| prefill 111K / 126K (with the table) | 3,624 / – | **7,214–7,244 / 7,149 tok/s** (without the table: 5,269–5,274 at 111K) | **+37 %** |
| TTFT at a 126K prompt | – | **17.6 s** (mit Tabelle; 24,0 ohne) | – |
| needles at 50 / 85 / 96 % of the window | – | **3/3 · 3/3 · 3/3** exact | – |
| German prompt panel (3 prompts) | – | 156.5–160.5 tok/s | – |
| 25-min soak (5 rounds of panel + needles + German) | – | 153.8–161.5 tok/s, no errors, junction ≤ 87 °C | – |

The gains came from, in order: the engine build (patches above), a **Qwen4-shape hipBLASLt table** (see `hipblaslt/`: all 656 dense prompt GEMMs of a 32K prefill otherwise fall back to plain hipBLAS; with the table 0 fallbacks and **+37 % prefill at 111K**, TTFT 21.2 -> 15.4 s), the pruned draft vocabulary
(+6.3…7.9 % decode in 5 pairs), `--prefill auto:32768` (+3.5…4 % long-prompt prefill),
`STRATA_Q8_PACKED=0` (+1.5…2 %, +713 expert slots), and an optional −160 mV/MCLK 1350 LACT profile
(+8 % prefill, +1…4 % decode — **not** part of the proof, which is stock). The 20 levers that did not
help are listed with their numbers in `REPORT.md` (spec 3/5/6/8, `--mtp-q4`, `--kv-grow`, `--kv fp16`,
`--batch 2`, most gfx11 env switches, …). Full experiment log: `PLAN.md`, `THEORY.md`, `arms.jsonl`
(163 arms), `ledger.jsonl`.

**One stream saturates the card:** two concurrent requests serialise (143 tok/s together); with
`--batch 2` they split the same 139 tok/s (71/73 per stream). Concurrency buys no throughput here.

## Notes for a replicator

- **Keep the card out of the driver's memory-migration path.** At 99 % VRAM the OS occasionally moves
  GPU-visible pages and the driver stalls that request for 0.3–8.5 s (visible in the engine log). It is
  rare on short requests and shows up in prefill measurements; `--vram-reserve-mib 768`,
  `STRATA_RESIDENT_HEADROOM_GIB=4` and `--kv-grow` were all neutral or slightly negative, so this launch
  keeps 512 MiB and documents the effect instead.
- **Draft vocabulary choice.** `latin.bin` (this launch) covers Latin-script languages and code;
  `en.bin` is 40,525 rows and measured equal-to-slightly-better on English; a subset built from a small
  corpus (14,779 rows) was *slower* because draft acceptance dropped. See `draft-vocab.md`.
- **The 128K window works at 96 % of it** (125,687-token needle, answer exact) but a request above
  131,072 tokens is refused — keep `--max-context 131072`.
- Prompt caching works: second turn of an 8,907-token conversation answers with **0.18 s** TTFT
  (cold first turn 2.93 s).

## Files

The lab notes below (`REPORT.md`, `PLAN.md`, `THEORY.md`) are kept in the original German;
`README.md` is the English summary.

`REPORT.md` (full hill-climb report), `PLAN.md` (every arm, in order), `THEORY.md` (byte/ceiling
arithmetic), `arms.jsonl` (one JSON per arm), `ledger.jsonl` (bench runs), `engine-patch.diff`,
`build-log-excerpt.txt`, `engine-log-excerpt.txt`, `config.json` + `config.sha256` (the launch config
text), `machine.json`, `draft-vocab.md`, `soak-thermal.log`, `lab-try.log`, and `hipblaslt/` (the table, its shapes file, the before-fallback log and the tuner command).
