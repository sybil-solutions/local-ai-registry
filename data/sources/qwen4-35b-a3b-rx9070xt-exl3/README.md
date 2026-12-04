# Qwen4-35B-A3B on one RX 9070 XT 16 GB (ExLlamaV3 + TabbyAPI, EXL3 3.65 bpw + DFlash2, vision, 256K)

Owner runs on Parth Thakre's machine, 2026-12-04.

| | |
|---|---|
| Card | AMD Radeon RX 9070 XT 16 GB (`gfx1201`, Navi 48; 16,304 MiB reported in `probe.json`), 57 MiB idle baseline (desktop on the CPU's iGPU; three pre-ballast matrix cells started at 1,390–1,769 MiB before ballast settled) |
| Host | Ryzen 7 9700X (8 cores, AVX-512), 32 GB DDR5, Fedora 45, kernel 7.3.6, weights on a WD_BLACK SN7100 NVMe SSD |
| Engine | ExLlamaV3 `ba40190` (v1.6.9 plus 12 commits on `dev`, with Qwen4-MoE) plus `patches/exllamav3-rdna4.patch` from `parth-thakre/exl3-rdna4-recipes@ef49df1` (byte-identical to `git diff ba40190 3af17edc`), TabbyAPI `4d49d47` unpatched, PyTorch 2.13 + ROCm 7.2 wheels |
| Weights | `turboderp/Qwen4-35B-A3B-exl3@4e07bf6` (branch `3.65bpw_h5_ng8`, 26 files, 38.80 GB, Apache-2.0) and `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b2` (4 files, 0.79 GB, BF16): all 30 files verified against the Hub (`evidence/weights-sha256.txt`) |
| Launch | `registry/launches/exllamav3-rdna4-qwen4-35b-a3b-exl3-3.65bpw-dflash2-vision-256k-rx-9070-xt-16gb.json` (host program, `serve/run_tabby_qwen4.sh` from `parth-thakre/exl3-rdna4-recipes@ef49df1`) |

Every run in this bundle ran on the exact shipped ExLlamaV3 tree (`ba40190` + `3af17edc`), TabbyAPI `4d49d47`, and `qwen4-effort-aliases.jinja` chat template (no fallback).

The profile (`serve/config.qwen4.yml` in the recipe): a 262,144-token 4-bit KV cache shared by up to 4 requests (one
request can use 261,888), RadixArk's DFlash2 drafter at 7 tokens per step and at most 16 rows per step over all
requests, vision with the tower in system RAM, 128 of each layer's 256 routed experts in system RAM run on the CPU
(`SPLIT=128`) from an unpinned `MADV_HUGEPAGE` arena (`PINNED=0`), and the 20.80 GB 8-bit n-gram embedding table read
from disk per token (`NGRAM_RAM=0`). Only 10 of Qwen4's 40 layers keep keys and values (the other 30 are Gated
DeltaNet), so 256K fits in 13,942 MiB loaded / 14,790 MiB whole-sweep peak (13.62 / 14.44 GiB on the card).

## Registry proof run (`lab.py try --on endpoint`)

`evidence/lab-try/` and `lab/runs/rx-9070-xt-16gb.qwen4-35b-a3b.exllamav3-rdna4-qwen4-35b-a3b-exl3-3.65bpw-dflash2-vision-256k-rx-9070-xt-16gb.256k.20261204T183141.json`.

- **Launch:** started directly with unmodified `serve/run_tabby_qwen4.sh` from `parth-thakre/exl3-rdna4-recipes@ef49df1`
  (no env overrides → `SPLIT=128 PINNED=0 DRAFT=dflash2 NGRAM_RAM=0`, `disable_auth: false`, `log_auth_keys: false`)
  against a clean `tabbyAPI@4d49d47` checkout initialized with `serve/config.example.yml`,
  `serve/templates/qwen4-effort-aliases.jinja` and `serve/templates/LICENSE.qwen4-apache2`, and a `models/` directory
  containing symlinks to only the two pinned weight folders (TabbyAPI resolves symlinks when logging paths).
- **Template:** `evidence/lab-try/server.log` confirms `Using template "qwen4-effort-aliases" for chat`; a two-request
  check on the same server (`evidence/lab-try/alias_smoke.json`) verified `reasoning_effort: "none"` returned
  `has_reasoning: false` and `"medium"` returned `has_reasoning: true`.
- **Gates:** `lab.py try --on endpoint` on `main` `f57651e9` passed all 6/6 gates and wrote both the run record
  in `lab/runs/` and the recipe JSON directly:
  - `load`: `Qwen4-35B-A3B-EXL3-3.65bpw` (`Model loaded in 8.0 s` in `server.log`)
  - `chat`: passed (`stop`)
  - `reasoning`: `130` (122 thinking chars)
  - `tools`: single `get_weather({"city": "Paris"})` call + random code `f7536d3c` recalled (`calls_again: 0`)
  - `context`: recalled `58213` from 213,582 tokens in 131.5 s (**1,624 tok/s**)
  - `speed`: **61.7 tok/s** (1,097 tokens over 17.8 s, `counted: "tokenizer"`)
  - PyTorch failed allocations: none (`evidence/lab-try/server.log`).

## Adapted `PROTOCOL.md` sweep, needles & memory (`SPLIT=128 PINNED=0 DRAFT=dflash2`, 256K, 4 slots)

`evidence/sweep-split128-pin0/`. Same exact build (`ba40190` + `3af17edc`), `qwen4-effort-aliases` loaded cleanly
(`Model loaded in 7.1 s`), and identical model/cache/draft/memory settings. Runs an adapted OpenAI-streaming version of
the recipe kit's `PROTOCOL.md` sweep (`tools/sybil_protocol_run.py`, capping decode at `max_tokens: 4096`), followed by
the recipe kit's unmodified `tools/needle.py` at two lengths. `memwatch-full.csv` (`memwatch.sh`) started before the server;
`amd_vram_power.csv` sampled amdgpu sysfs VRAM and power once a second from the first request on.

| | |
|---|---|
| Needle, `needle.py` at depth 0.6 | 139,080 tokens: recalled `3780-1871` in 71.3 s; 260,951 tokens: recalled `2328-2869` in 105.9 s |
| Prefill (TTFT, median of 3 fresh prompts) | 13.7k: 1,904 · 27.4k: 1,951 · 55.5k: 1,930 · 112.0k: 1,899 tok/s |
| Decode, aggregate (median of 2 rounds, 4,096 cap) | 1 stream: 70.6 (rounds 61.6, 79.6) · 2: 81.6 · 3: 102.7 · 4: 127.5 tok/s; 1 stream after a 55,252-token prefix (`C1@32k` bucket): 74.4 |
| VRAM (sysfs, whole card) | 13,942 MiB after loading, 14,790 MiB whole-sweep peak (1,514 MiB / 1.48 GiB free of 16,304 MiB) |
| MemAvailable fall (first sample minus lowest) | 12.95 in `memwatch.sh` KiB/1e6 units = **13.26 decimal GB** / **12.35 GiB** (24.17 to 11.22 in CSV) |
| Swap | 8.09 GB before start, 7.99–8.09 GB during run (0.00 GB growth) |
| GPU power | 227.7 W mean, 283.0 W max (246 / 215 / 227 / 224 W during C1–C4 decode) |
| PyTorch failed allocations | none (`server.log`) |

## Core, features, desktop-sharing matrix & draft ablation (same exact build `ba40190` + `3af17edc`)

| run | settings | what it shows |
|---|---|---|
| `evidence/core-and-matrix-pin0/` | `PINNED=0`, `qwen4-effort-aliases` loaded | **Core (`SPLIT=128`):** 13,758 MiB fdinfo loaded, 14,331 MiB peak; six 1,000-token greedy coding prompts **127.3 tok/s** server (121.0–133.4, wall 121.6, 49.5–56.8% draft accept, 52.7% overall); 2 / 3 / 4 at once: **152.4 / 180.3 / 213.0 tok/s** combined (4× accept 79.9%); sampled prose 55.3 (t=0.7) / 51.5 (t=0.8). **Matrix (`PINNED=0`, 33k needle + 600-tok decode):** `SPLIT=128` passes 0 MiB ballast (14,659 MiB peak, 147.3 single / 224.1 4×) and fails 1,900 MiB; **`SPLIT=144`** (12,910 MiB fdinfo) passes 1,900 MiB ballast directly with `PINNED=0` (16,001 MiB peak, 303 MiB spare, 131.3–135.3 single / 187.2–194.9 4×); **`SPLIT=160`** (11,996 MiB fdinfo) leaves >1.1 GiB spare next to 1,900 MiB ballast (15,173 MiB peak, 117.4–120.2 single / 174.8–178.8 4×) |
| `evidence/features-and-matrix-pin1/` | `PINNED=1`, `qwen4-effort-aliases` loaded | **Features (`SPLIT=128`):** vision 640×360 (`5432`) and 1920×1080 (`1172`, red circle and blue square on both) PASS; `qwen3_coder` tool calls non-streamed, streamed SSE (`role: assistant`) and multi-turn PASS; all 8 `reasoning_effort` values (off/none/low/minimal/medium/high/xhigh/max) PASS. **Core (`SPLIT=128 PINNED=1`):** 95.2 seq6, 124.7 / 147.0 / 172.0 at 2×/3×/4× (`PINNED=0` beats `PINNED=1` by +34% alone and +24% at 4×). **Matrix (`PINNED=1`):** `SPLIT=128` passes 1,000 MiB ballast (15,968 MiB peak, 33k needle) and fails 1,900 MiB; `SPLIT=160` passes 0/1,000/1,900 MiB; DFlash2 beats 3-bit `DRAFT=mtp` at both 1× and 4× (95.7 / 167.1 vs 62.6 / 137.7 tok/s; `DRAFT=none` 30.6 / 97.0); `NGRAM_RAM=1` exits cleanly on 32 GB (20.8 GB table needs 48–64 GB RAM) |

## Launch numbers

- `needs.host_ram_gb` is 14: `memwatch.sh` divides Linux `/proc/meminfo` KiB by 1,000,000, so the 261K sweep's
  MemAvailable fall (12.95 in CSV) is **13.26 decimal GB** (12.35 GiB), rounded up to 14 GB. Swap never rose above its
  pre-run baseline.
- `needs.disk_gb` is 39.59: the 26 quant files (38,803,126,416 bytes) plus the 4 drafter files (790,333,844 bytes), in
  decimal GB (`evidence/weights-sha256.txt`). `needs.fast_storage` is `nvme` because the 20.80 GB 8-bit n-gram table is
  read from disk per token. The build's `size_gb` in `models.json` is the quant alone, 38.80.

## Weights

`turboderp/Qwen4-35B-A3B-exl3` (`3.65bpw_h5_ng8`, revision `4e07bf6fa3dcf1a1d9cd6d7c0a05e37854e2e493`, Apache-2.0):
self-calibrated (`384×4096`) EXL3 v1.6.9 quant with `bits: 3.65`, `head_bits: 5`, `vision_bits: 6`, `mtp_bits: 3`,
`out_scales: auto`, `codebook: mul1`, and an 8-bit `ngram_embedding.safetensors` (20.80 GB), shipping both `LICENSE`
and `chat_template.jinja`. turboderp's model card reports KLD 0.0630 and PPL 1.4871 (vs BF16 1.43985). RadixArk's
DFlash2 repo (`cb9d9b2`) has no license file, so neither the recipe nor this registry redistributes it: the launch
downloads it from the Hub at the pinned revision.

## Files

- `evidence/lab-try/`: `server.log`, `lab_try.log`, and `alias_smoke.json` from the authentic `serve/run_tabby_qwen4.sh`
  + `lab.py try --on endpoint` proof run (paired with `lab/runs/rx-9070-xt-16gb.qwen4-35b-a3b...20261204T183141.json`).
- `evidence/sweep-split128-pin0/`: `sweep.json`, `sybil_summary.json`, `needle_131072.json`, `needle_245760.json`,
  `server.log`, `config.yml`, `memwatch-full.csv`, `memwatch.csv`, `amd_vram_power.csv`, `probe.json`,
  `free-before.txt`, and `rocm-smi-before.txt`.
- `evidence/core-and-matrix-pin0/` and `evidence/features-and-matrix-pin1/`: `summary.json`, TabbyAPI configs, and
  server logs.
- `evidence/weights-sha256.txt`: sizes and sha256/git-oid of all 30 weight files checked against the Hub.
- `tools/sybil_protocol_run.py`, `tools/bench_qwen4_recipe.py` (paths expand `~` via `Path.expanduser()` with env
  overrides), and `tools/vision/` (the two test cards `5432` and `1172`).

Paths under the home directory are written `~` in every file here.
