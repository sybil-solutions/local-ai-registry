# Apple M1 Max 32 GB: Qwen4-35B-A3B, owner-machine evidence

Evidence for `registry/recipes/apple/apple-m1-max-32gb/qwen4-35b-a3b.llama.cpp.128k.json` (engine
`llama.cpp-metal-qwen4-35b-a3b-q4-k-m-128k-apple-m1-max-32gb@128311ec476f`, weights
`ggml-org/Qwen4-35B-A3B-GGUF@139730111990ae9f6dee8c4660d15a3b7a127c95`, `Qwen4-35B-A3B-Q4_K_M.gguf`). One session on
one machine (2026-12-04): tuning sweep across KV types, ubatch sizes, `--poll`, and optional MTP sidecar, then the
`lab/lab.py try --on endpoint` run that wrote the recipe, then a cold needle request near the full 128K window, with a
1 Hz memory log running throughout the last two.

## Machine and engine

MacBook Pro 14-inch 2021 (`MacBookPro18,4`), Apple M1 Max, 24-core GPU, 32 GB unified memory, 400 GB/s. macOS 27.2.1
(26B131), AC power. `iogpu.wired_limit_mb` left at 0 (llama.cpp reports a 26,800.60 MB / 25,559 MiB recommended working
set). Details in `host.json`.

Engine: the official `llama-b12977-bin-macos-arm64.tar.gz` (ggml-org release `b12977`, commit `1579b0254`, v1.1.1-dev,
which includes `74e7f4465 model: qwen4 (#33626)`), unpacked from the verified tarball into a clean directory. The
weights file matches the HF LFS sha256 (`064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea`) of revision
`13973011`.

## Architecture & memory fit (`--lazy-mode auto`)

Qwen4-35B-A3B is a 40-layer hybrid MoE (35B total / 3B active, 256 routed experts with 8 active + 1 shared) alternating
3 Gated DeltaNet linear-attention layers with 1 Qwen Sparse Attention (QSA) layer, plus a 20B per-layer n-gram embedding
table at layer 2 (`per_layer_token_embd.weight`). Under llama.cpp's default `--lazy-mode auto`, the 13,428 MiB n-gram
table stays on NVMe SSD and is read on demand rather than loaded into RAM.

Metal buffers at `-c 131072 -np 1 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0` (`-lv 4`):
- `MTL0_Mapped` weights: **20,628 MiB** (`405.88 + 20,222.60 MiB`)
- `MTL0` KV cache (`q8_0`, 10 attention layers, 131,072 cells): **1,360 MiB**
- `MTL0` indexer KV cache (`q8_0`, 10 layers, 131,072 cells): **340 MiB**
- `MTL0` Gated DeltaNet recurrent state: **63 MiB**
- `MTL0` compute buffer (`ub=512`): **640 MiB**
- **Total MTL0**: **23,031 MiB (22.49 GiB)** out of **25,559 MiB (24.96 GiB)** recommended working set (~2.47 GiB headroom).

## Results

| | lab run (recipe proof) | full-window probe |
|---|---|---|
| harness | `lab/lab.py try` gates | `probe_full.py` |
| gates | load chat reasoning tools context speed: 6/6 | needle: pass (`58213`) |
| context prompt tokens | 106,264 (81.1% of 131,072) | 125,705 (95.9% of 131,072; only 13 cached) |
| prefill | 337 tok/s end to end (315.7 s) | 344 tok/s cold end to end (365.5 s) |
| decode, 1 user | 33.0 tok/s (990 tokens in first 30 s, served tokenizer) | — |
| peak memory (memwatch: footprint + mapped weights) | 22.13 GiB (2.13 + 20.00) | 21.20 GiB (2.20 + 19.00) |

## Tuning summary

Tested on the same `llama-b12977` binary at `-c 131072` (steady-state `llama-server` timings on 3 coding/technical prompts + 4K cold prefill):

- **Baseline winner (`q8_0` KV, `-b 2048 -ub 512`, `--poll 0`, `--cache-ram 0`, no MTP)**: **42.5–43.1 tok/s** decode, **444.8 tok/s** 4K prefill, 2.47 GiB Metal headroom.
- **`--poll 0` vs `--poll 50`**: **42.92 vs 39.54 tok/s** (+8.5% decode) with zero CPU spin-wait.
- **`-ub 512` vs `256` / `1024`**: `ub=512` was fastest on both decode (42.48 vs 40.74 / 39.71 tok/s) and 4K prefill (444.8 vs 423.1 / 443.8 tok/s).
- **Rejected — `f16` KV at 128K**: exceeds the 25.5 GiB Metal working set and thrashes to 0.93 tok/s.
- **Rejected — MTP sidecar (`mtp-Qwen4-35B-A3B-Q4_K_M.gguf`, 1.29 GB)**: adds ~1,909 MiB on MTL0 (OOM/thrash with `q8_0` KV even with `-ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 64`). With `q4_0` KV it fits, but is still slower than no-MTP (`n_max=2`: 42.23 tok/s decode / 384.6 tok/s prefill, 63.9% acc; `n_max=3`: 39.62 tok/s; `n_max=4`: 32.55 tok/s) because verifying `1+K` tokens across 256 MoE experts multiplies unique expert weight reads per step and adds a second prefill pass.
- **Rejected — `--spec-type ngram-mod`**: dropped mean fresh-text decode from 42.48 to 38.34 tok/s due to the same MoE multi-token verify cost on rejected drafts.

## Files

| file | role | sha256 |
|---|---|---|
| `../../../../lab/runs/apple-m1-max-32gb.qwen4-35b-a3b.llama.cpp-metal-qwen4-35b-a3b-q4-k-m-128k-apple-m1-max-32gb.128k.20261204T132024.json` | the run record written by `lab.py try` | `cb6ee65a0e7ef865139075a940db50e6899b2e2a7614c815cf5adec84f594940` |
| `lab-try.log` | the lab's console output | `eaa2ec285ca38eedd1566923c783666b6d6ad3534172a146919fbbb84b205d9c` |
| `run-server.log` | server log for the lab run and the probe | `7c3f3724c449fe10db787e051ab38d47b49a1ddde03abbc04a4bd641a732b72a` |
| `run-server.sh` | the measured launch | `896cbd7edc552fffbdef342c41550d0ee1e5b9b84b0bbf0a3cbcc7d15179646c` |
| `memwatch.jsonl` | 1 Hz memory log (GiB) | `0b1d5f766ef4eddf0bfc708e1bbdf42deab70482c9df20ae8d520dc2f63c92c9` |
| `memwatch.sh` | its sampler (`footprint`: phys_footprint + mapped weights) | `6aff9ad6ad1037a98c32d4fda8bf5e35dc14c7247d0e52f3773f4adfd710fca8` |
| `memwatch-reset.timestamp` | boundary: samples after it belong to the probe | `e8a6cf3eea4143590bea788c3b23f6bb2e58df8d263cd0b7023439dbc3068e78` |
| `probe_full.py` | full-window cold needle probe | `06e91a29eb89246f31c18c3b8d1a567230269588861a4aec33c48c2159ddb8c8` |
| `probe-full.json` | its result | `de409144f1e84c670ed4b6ba6b086ed4d04fb09dd0282eb5f920b9205de5b49f` |
| `host.json` | machine facts (identifiers omitted) | `c0ebdd1caeb9702138487880d2ea47a99e9b80a31dc46975a59074bf9f51c74e` |

Logs that name the running account's home directory have it replaced with `$HOME`.
