# Apple M5 Pro 64 GB — owner-machine evidence

Evidence for `registry/recipes/apple/apple-m5-pro-64gb/inkling-2-mini.strata.256k.json` (launch `strata-metal-inkling-2-mini-sq20-256k-m5-pro-64gb@10c1c71c268c`, weights `strata-engine/Inkling-2-Mini-Strata@5623ceb47d7a01db827460ce1c23e7818a75661b`, drafter `strata-engine/Inkling-2-Mini-DFlash2@04ecd36faef74e696f0a7b6b3c119264442a6234`) on the new card `registry/cards/apple/apple-m5-pro-64gb.json`.

One continuous session on one machine (`2026-12-02 07:41–07:47 UTC`): `lab/lab.py try --on endpoint` passing all 6 gates at 256K (`262,144` tokens) with a 1 Hz macOS memory log (`memwatch.jsonl`) running throughout.

## Machine

- Apple M5 Pro, 18-core CPU, 20-core GPU, Metal 4, 64 GB unified memory (307 GB/s spec), macOS 27.2.1 (`26B131`), internal APFS NVMe SSD (1.73 TB free), battery power during this run.
- `iogpu.wired_limit_mb` left at `0` (system default; Metal reports `workSet=51.8 GiB`, `maxBuf=38.9 GiB`).
- No other local model server was running. Details in `host.json`.

`host.json` and `memwatch.jsonl` stand in for `local-ai-recipe-kit`'s `probe.py` and `memwatch.sh`, which read Linux `/proc/cpuinfo` and `/proc/meminfo`.

## Engine & Fork Patch

Built from [`MahmoudHilani/Strata@5b57d5a45f0a15a3b88fff2c43cea3c64a2612d8`](https://github.com/MahmoudHilani/Strata/tree/5b57d5a45f0a15a3b88fff2c43cea3c64a2612d8) (branch `m5pro-inkling-lossless`, 4-file Metal patch on top of upstream Strata `v0.2.23` / `strata-inkling 0.1.70`):

1. `engine/src/inkling2/metal/ink_metal_m5max_cfg.h`: extends `M5MaxCfg::hardware_matches()` from M5 Max (`>=32` GPU cores) to M5 Pro (`>=16` GPU cores, `>=64 GiB` unified memory, Apple10 + Metal 4).
2. `engine/src/inkling2/metal/ink_metal_runner.h` + `ink_metal_backend.mm`: makes the DFlash 2 context cutoff runtime-configurable via `STRATA_INK_DFLASH2_CTX_CUT` (default remains `3072`; this launch sets `65536` so agent/coding turns up to 64K keep speculative drafting while long-context prefills above 64K automatically skip drafter overhead).
3. `engine/src/inkling2/metal/ink_metal_dflash2.h` + `ink_metal_runner.h`: skips early prefill chunks outside DFlash 2's 2,096-token sliding ring (`pos < prompt_len - 2080`), leaving the ring buffer identical while avoiding dead projection work on multi-chunk prefills.

Lossless precision settings: `STRATA_INK_M5MAX=1`, `STRATA_INK_M5MAX_I8_TRUNK=0`, `STRATA_INK_M5MAX_FP8_KV=0` (same SQv2-20 weights, FP16 trunk, FP16 KV cache).

## Results

| Metric | Measured value |
|---|---|
| Gates (`lab/lab.py try`) | `load`, `chat`, `reasoning`, `tools`, `context`, `speed` — **6/6 PASS** |
| Context gate prompt tokens | `184,730` tokens (cold unique filler, 70.5% of 262,144; gate requires >=60%) |
| Context gate retrieval | `"58213"` exact match in `355.0 s` (**`520 tok/s`** cold prefill) |
| Decode speed (concurrency 1) | **`41.6 tok/s`** (`1,095` tokens in `26.3 s`, natural-prose story, counted via `/v1/messages/count_tokens` served tokenizer) |
| Metal engine allocation | `TotalAlloc=34.36 GiB` (`18.04 GiB` SQv2-20 weights + `8,352 MiB` FP16 256K KV + `1,159 MiB` DFlash 2) |
| Memory during 6-gate run (`memwatch.jsonl`, 374 samples) | `engine_rss_gib`: `33.57–33.81 GiB`, `wired_gib` peak: `37.35 GiB`, `swap_gib`: **`0.00 GiB`** throughout |

## Files

| File | Role | SHA-256 |
|---|---|---|
| `../../lab-runs/apple-m5-pro-64gb.inkling-2-mini.strata-metal-inkling-2-mini-sq20-256k-m5-pro-64gb.256k.20261202T074745.json` | Untouched `lab/lab.py try` run record (`log` prefix `bc7552432a7a1eab`) | `a1823e824166a9fcf08811eda05f1a7af8617fc57de28dc3028d6e6912e9750c` |
| `lab-try.log` | Console output of `lab/lab.py try` | `98c0b43fe6371d3ef6d3679d42a25665f921eb3d91f24e6199f36a41d183a9d8` |
| `engine-startup.log` | Sanitized `strata-inkling` Metal startup & allocation log (`$HOME` substituted) | `fa2f5b491fdcc8d8cadefeb30375c885acdf7843be79d951b89ecff82ed9f870` |
| `memwatch.jsonl` | 1 Hz macOS `vm_stat` / `ps` memory log across the full run (374 samples) | `af2bdd9348e290ca3ff6157143fffee8bc7b16732ad0bc17ee501d817e3a26d7` |
| `host.json` | Machine & OS facts (personal identifiers omitted) | `ed30afe058d3565d92df116446a5b39d627d6e6ed52b8f3e01c2cd59339fd59d` |
