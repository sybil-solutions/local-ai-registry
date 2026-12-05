# Qwen4-35B-A3B on Intel Arc B390 / 64 GB unified memory (`llama.cpp` Vulkan)

Owner-run recipe package for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-GGUF` · `UD-Q4_K_M` + `BF16` vision projector + built-in MTP) on **Intel Arc B390 (Panther Lake / Xe3, 64 GB unified LPDDR5X)** served natively on the host by a Vulkan-tuned `llama.cpp` fork at a **262,144-token** context with `f16` KV cache and zero external draft model.

## Machine

| Part | Value |
|---|---|
| Card | Intel Arc B390 (Core Ultra X7 358H, Panther Lake / Xe3, 12 Xe3 cores, 64 GB unified LPDDR5X) |
| Host OS / Kernel | Omarchy (Arch Linux, `7.3.6-11-omarchy`, `x86_64`) |
| Mesa / Vulkan | `mesa 1:26.3.1-3`, `vulkan-intel 1:26.3.1-3` (ANV) |
| Power profile | `performance` |
| Runtime | Native host `llama-server` (`system_fingerprint: b12885-503f993a3`) |

## Engine & Weights

- **Engine:** `llama-server` built from [`synacktic/llama.cpp`](https://github.com/synacktic/llama.cpp/tree/503f993a3711c305a3565bfb939ce48e221d853d) branch `qwen4-b390-vulkan`, commit `503f993a3711c305a3565bfb939ce48e221d853d` (see [docs/backend/Vulkan-Qwen4-B390.md](https://github.com/synacktic/llama.cpp/blob/503f993a3711c305a3565bfb939ce48e221d853d/docs/backend/Vulkan-Qwen4-B390.md)):
  - **Load-time Qwen4 auto-fold & PLE/HC fusions (`11ec973f0`)**: automatic in-memory `ffn_gate_inp` F32→F16, `ple_conv1d`→F32, and `hc_*_norm` pre-scaling (`LLAMA_QWEN4_NO_FOLD=1` disables for parity checks), bit-exact 3-op `HC_POST_GATE`, and fused dilated PLE causal conv + SiLU (`29×` faster).
  - **QSA sparse Xe FA & `O(N)` radix top-k (`b9aab5984`)**: `BLOCK_SIZE=256` subgroup-coalesced `topk_radix_select.comp` for `K >= 128` (`53.7×` faster prefill, `10×` faster decode on QSA `K=512`), `MASK_FIRST_BIT` sparse prefill tile skip, and `SPARSE=1` Xe coopmat sparse FA for decode, MTP verify, and deep sparse prefill.
  - **Vectorized staging/mask/compact & Xe2/Xe3 tuning (`e84738e26`)**: `vec4 → f16vec4`/`bf16x4` `contig_copy.comp`, `+64`-element F16 B-stride padding (`K >= 4096`), small-M `Q8_0` decode no-`Q8_1` path, `uvec4` `top_k_mask.comp`, and `f16vec4` subgroup-coalesced `flash_attn_sparse_compact.comp`.
  - **Intel Xe XMX coopmat prefill & SIMD16 decode for `LIGHTNING_INDEXER` (`99617787d`)**: `lightning_indexer_xe.comp` (`4.2–4.8×` faster prefill) and `lightning_indexer_decode.comp` (`~10×` faster decode), strictly closer to pure-FP32 ground truth at 8K (`Mean KLD 0.0447` vs upstream `0.0482`).
  - **Fused `GET_ROWS+LIGHTNING_INDEXER` & `TOP_K_MASK+SPARSE_FA` (`1e1749fc4`)**: gathers F16 pooled keys directly from `kpool_cache.pooled` (`5×` less DRAM traffic) and emits sorted sparse indices in `O(n_top)` via 256-thread SLM bitonic sort (`SPARSE=2` zero-mask skip + head-major WG mapping), fusing 10/10 QSA layers with bit-exact 8K parity (`Same top p = 100.000%`).
  - **Compute-only Vulkan barriers, fused MTP `sync+draft`, & model-owned `q4_K` MTP head (`16bd712ec`)**: transfer-aware `GGML_VK_COMPUTE_BARRIER_ONLY=1` (`11,795/11,795` `test-backend-ops` PASS, `+1.6%` decode at zero extra VRAM), strided `SIGMOID_MUL` fusion (`82/82` fused), fused MTP `sync+draft` batching on pure-KV draft contexts (`-1.24–1.45 ms/step`, `+1.4 tok/s`), model-owned draft-only `LLAMA_MTP_HEAD_QUANT=q4_K` (`98,304` rows allocated via `llama_model::add_aux_buffer()`, keeping target `model.output` untouched), partial-vocab host logit copy (`-inf` tail fill instead of GPU `FILL+CONCAT`), and 2D `eh_proj` reshape.
  - **`RMS_NORM_MUL_SIGMOID_MUL`, `SILU_MUL_MAT`, `Q8_0` MMV A-hoisting, & small-M prefill F16-staging skip (`fa1b8cd05`)**: fuses all 30 GDN `RMS_NORM+MUL+VIEW+SIGMOID+MUL` chains into one zero-SLM subgroup kernel, hoists quantized `A` loads across `NUM_COLS<=4` in `mul_mat_vec.comp` with strided `SILU_MUL_MAT` fusion (eliminating 81 `SILU` dispatches + 81 barriers in HC blocks), routes Intel Xe2/Xe3 `Q8_0` `n<=4` short-K (`k<=512`) and small-M large-K (`m<=512, k>=4096`) projections to exact-`F32` `mul_mat_vec` (3.6×–4.1× tighter PPL fidelity vs CPU FP32), skips redundant `F32→F16` B staging in `m<=512, k>=4096` prefill (`hc_down_inject` `141.6 → 84.9 ms`, `1.66×` faster, `RMS Δp = 0.000%`), and drops 11 redundant attention `gate` `ggml_cont_2d` copies (`Same top p = 100.000%`).
  - **Upstream global MTP `hnorm` (`#33778`), `IQ4_NL` scalar MMQ (`#31764`), & safety fixes (`f2d753f29`)**: normalizes `nextn.hnorm` across the full `hc * n_embd` (`8192`) width (matching vLLM/SGLang on self-fed draft steps), unlocking probabilistic `draft-mtp` at `n-max=2` (`42.85 tok/s` 4-task mean, `49.75 tok/s` Lab reasoning, `38.4 tok/s` Lab `speed`), plus `rms_norm_mul_rope` OOB clamp (`#33705`), `IQ4_NL` scalar integer-dot MMQ (`#31764`), failed-decode slot prompt clearing (`#33777`), and zero-size async read guard (`#33709`).
  - **Built-in MTP speculation & memory layout**: probabilistic `draft-mtp` (`n-max=2`, `p-min=0`, `LLAMA_MTP_HEAD_ROWS=98304`, `LLAMA_MTP_HEAD_QUANT=q4_K`, `GGML_VK_MAX_NODES_PER_SUBMIT=1500`, zero external draft file), `--cache-ram 0` to avoid dumping multi-GB 200K KV snapshots into host RAM, and lazy-mmap NVMe residency for the 10.73 GiB per-layer n-gram PLE table (`-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`).
- **Weights:** `unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c`:
  - `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` — `23,664,328,800` bytes, SHA-256 `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76`
  - `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` — `11,520,258,240` bytes, SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
  - `mmproj-BF16.gguf` — `902,822,144` bytes, SHA-256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`

## Reproduce

1. Download and verify pinned weights:
   ```bash
   bash data/sources/qwen4-35b-a3b-b390-vulkan/tools/download-weights.sh ~/models/Qwen4-35B-A3B-GGUF-85a51187
   ```
2. Clone and build `llama-server` from the pinned commit:
   ```bash
   git clone https://github.com/synacktic/llama.cpp.git
   git -C llama.cpp checkout 503f993a3711c305a3565bfb939ce48e221d853d
   cmake -S llama.cpp -B llama.cpp/build -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
     -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
     -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
     -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
   cmake --build llama.cpp/build --target llama-server -j"$(nproc)"
   ```
3. Run the server + unmodified `lab/lab.py try --on endpoint` + uncapped vision & 1 Hz memory capture:
   ```bash
   MODELS_DIR=~/models/Qwen4-35B-A3B-GGUF-85a51187 \
     LLAMA_DIR="$PWD/llama.cpp" \
     bash data/sources/qwen4-35b-a3b-b390-vulkan/tools/run-lab.sh
   ```
4. Regenerate catalog & validate:
   ```bash
   make all && make check
   ```

## Lab Results (2026-12-08, Unmodified `lab/lab.py try --on endpoint`)

Run record: `data/lab-runs/intel-arc-b390-64gb.qwen4-35b-a3b.llama.cpp-vulkan-qwen4-35b-a3b-ud-q4-k-m-256k-arc-b390.256k.20261208T133933.json` (`log: sha256:294d2c47888ce8c5`, `launch_sha256: 05dae10a164dbd12ffdc3151b71fbe234e8b042b4258a30a4f88f5aedd171684`).

| Gate / Metric | Result |
|---|---|
| `load` | **PASS** — healthy after `47s` (including load-time `q4_K` MTP head quantization), served `qwen4-35b-a3b` (`evidence/load.txt`) |
| `chat` | **PASS** — `"Red, yellow, blue..."`, finish `stop`, **`43.46 tok/s`** (`mean len 2.32`, `66.2%` MTP accept @ `n=2`) |
| `reasoning` | **PASS** — `122` thinking chars, exact answer `"130"`, **`49.75 tok/s`** (`mean len 2.57`, `78.3%` MTP accept @ `n=2`) |
| `tools` | **PASS** — `get_weather({"city":"Paris"})`, `120` thinking chars, exact code `"72103038"`, finish `stop`, **`43.48–43.79 tok/s`** (`mean len 2.25`) |
| `context` (256K window) | **PASS** — `213,582` prompt tokens in `255.3 s` (**`837 tok/s`** end-to-end; server prompt eval **`839.20 tok/s`**, decode **`37.93 tok/s` at 213K depth** with `mean len 2.33`), exact recall `"58213"` |
| `speed` (30 s uncapped window) | **PASS** — **`38.4 tok/s`** (`1,153` client tokens in `30.0 s`, `counted: "tokenizer"`; full `1,537` client / `1,541` server tokens in `41.1 s`) |
| Vision check (64×64 red PNG, uncapped) | **PASS** — `"Red"`, finish `stop`, **`41.10 tok/s`** (`mean len 2.16`, `evidence/vision.json`) |
| Memory (1 Hz trace, `evidence/memwatch.csv`) | Peak GPU GTT **`36,831 MiB` (`35.97 GiB`)**, min `MemAvailable` **`14,930 MiB` (`14.58 GiB`)**, max `MemAvailable` drop `16,608 MiB` (`16.22 GiB`); `needs.host_ram_gb: 38`, `needs.disk_gb: 36.1`, `needs.fast_storage: "nvme"` |

## Vulkan Hill-Climb Summary (`llama-bench` & `llama-server`)

Measured on the same machine with unmodified `unsloth/Qwen4-35B-A3B-GGUF@85a51187` (`UD-Q4_K_M`, `f16` KV, `-fa 1 -b 4096 -ub 2048 -ot per_layer_token_embd=CPU`):

| Test | Baseline (`342400a15`) | Final (`00eae3d3f`) | Speedup |
|---|---:|---:|---:|
| `llama-bench` `pp2048` (`d=0`) | `958.88` tok/s | **`1313.06 ± 13.63` tok/s** | **+36.9%** |
| `llama-bench` `tg128` (`d=0`) | `27.08` tok/s | **`29.76 ± 0.17` tok/s** | **+9.9%** |
| `llama-bench` `pp2` (`d=0`) | — | **`52.00 ± 0.34` tok/s** | `38.5 ms` verify |
| `llama-bench` `pp2048` (`d=16384`) | `324.56` tok/s | **`1006.47 ± 6.72` tok/s** | **3.10×** |
| `llama-bench` `tg128` (`d=16384`) | `25.30` tok/s | **`27.80 ± 0.13` tok/s** | **+9.9%** |
| `llama-bench` `pp2048` (`d=65536`) | `564.95` *(C1)* | **`835.84` tok/s** | **+48.0%** *(vs C1)* |
| `llama-bench` `tg64` (`d=65536`) | — | **`26.31` tok/s** | **93% of `d=0`** |
| `llama-bench` `pp2048` (`d=184320`) | — | **`749.30` tok/s** | **2.31× faster at 185K than baseline at 16K** |
| `llama-bench` `tg32` (`d=184320`) | — | **`22.53` tok/s** | plain decode before MTP |
| `llama-server` 4-task mean (`code/edit/math/prose`, 256K `f16` KV + vision) | `27.12` tok/s *(plain)* | **`42.85` tok/s** *(built-in `draft-mtp` `n=2`, `#33778` global `hnorm`, `q4_K` head, `fuse_sync`)* | **+58.0%** |

- Unit tests: `11,795/11,795` `test-backend-ops -b Vulkan0 -o MUL,UNARY,RMS_NORM,LIGHTNING_INDEXER,TOP_K,FLASH_ATTN_EXT,MUL_MAT,MUL_MAT_ID,GET_ROWS,CPY,CONT,CONCAT,FILL` PASS with `GGML_VK_COMPUTE_BARRIER_ONLY=1`.
- Numerical parity: `lightning_indexer_xe.comp` matches pure-FP32 reference to `<= 6.2e-6` (`512/512` top-512 overlap) with lower 8K KLD against pure FP32 (`0.0447`, `Same top p 95.02%`) than upstream FP16-dot (`0.0482`, `94.75%`); Commit 5 fusions, Commit 6 `GGML_VK_COMPUTE_BARRIER_ONLY=1`, Commit 7 `skip_f16_b_small_m`, and zero-copy attention `gate` are bit-exact (`Same top p = 100.000%`, `RMS Δp = 0.000%`); against exact CPU FP32 (`-ngl 0`, 512 tok), Commit 7 cuts Vulkan ΔPPL by **3.6×** on prefill (`+0.0309 → +0.0086`) and **4.1×** on `-ub 2` decode (`+0.1002 → +0.0244`).

## Evidence Bundle

All artifacts under `evidence/` were captured during the acceptance run (`run-lab.sh`):
- `evidence/host.json` — kernel, Mesa/ANV versions, power profile, `llama.cpp` commit, pre-run `/proc/meminfo`
- `evidence/rendered-launch.txt` — exact launch command line + environment
- `evidence/load.txt` — health-check elapsed time (`healthy after 47s`)
- `evidence/lab-try.log` — `lab/lab.py try --on endpoint` output
- `evidence/server.log` — full `llama-server` timing & slot logs across all 6 gates + vision check
- `evidence/vision.json` — uncapped multimodal chat completion response (`"Red"`, `41.10 tok/s`)
- `evidence/memwatch.csv` & `evidence/memwatch-summary.txt` — 1 Hz `MemAvailable`, `drm-resident-gtt`, process RSS, and swap trace
