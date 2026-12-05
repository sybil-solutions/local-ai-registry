# Qwen4-35B-A3B on Intel Arc B390 / 64 GB unified memory (`llama.cpp` Vulkan)

Owner-run recipe package for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-GGUF` · `UD-Q4_K_M` + `BF16` vision projector + built-in MTP) on **Intel Arc B390 (Panther Lake / Xe3, 64 GB unified LPDDR5X)** served natively on the host by a Vulkan-tuned `llama.cpp` fork at a **262,144-token** context with `f16` KV cache and zero external draft model.

## Machine

| Part | Value |
|---|---|
| Card | Intel Arc B390 (Core Ultra X7 358H, Panther Lake / Xe3, 12 Xe3 cores, 64 GB unified LPDDR5X) |
| Host OS / Kernel | Omarchy (Arch Linux, `7.2.15-1-omarchy`, `x86_64`) |
| Mesa / Vulkan | `mesa 1:26.2.5-1`, `vulkan-intel 1:26.2.5-1` (ANV) |
| Power profile | `performance` |
| Runtime | Native host `llama-server` (`system_fingerprint: b12879-e41660482`) |

## Engine & Weights

- **Engine:** `llama-server` built from [`synacktic/llama.cpp`](https://github.com/synacktic/llama.cpp/tree/e41660482152b332a14bee05edb33c9589e355ca) branch `qwen4-b390-vulkan`, commit `e41660482152b332a14bee05edb33c9589e355ca` (see [docs/backend/Vulkan-Qwen4-B390.md](https://github.com/synacktic/llama.cpp/blob/e41660482152b332a14bee05edb33c9589e355ca/docs/backend/Vulkan-Qwen4-B390.md)):
  - **Load-time Qwen4 auto-fold & PLE/HC fusions (`11ec973f0`)**: automatic in-memory `ffn_gate_inp` F32→F16, `ple_conv1d`→F32, and `hc_*_norm` pre-scaling (`LLAMA_QWEN4_NO_FOLD=1` disables for parity checks), bit-exact 3-op `HC_POST_GATE`, and fused dilated PLE causal conv + SiLU (`29×` faster).
  - **QSA sparse Xe FA & `O(N)` radix top-k (`b9aab5984`)**: `BLOCK_SIZE=256` subgroup-coalesced `topk_radix_select.comp` for `K >= 128` (`53.7×` faster prefill, `10×` faster decode on QSA `K=512`), `MASK_FIRST_BIT` sparse prefill tile skip, and `SPARSE=1` Xe coopmat sparse FA for decode, MTP verify, and deep sparse prefill.
  - **Vectorized staging/mask/compact & Xe2/Xe3 tuning (`e84738e26`)**: `vec4 → f16vec4`/`bf16x4` `contig_copy.comp`, `+64`-element F16 B-stride padding (`K >= 4096`), small-M `Q8_0` decode no-`Q8_1` path, `uvec4` `top_k_mask.comp`, and `f16vec4` subgroup-coalesced `flash_attn_sparse_compact.comp`.
  - **Intel Xe XMX coopmat prefill & SIMD16 decode for `LIGHTNING_INDEXER` (`99617787d`)**: `lightning_indexer_xe.comp` (`4.2–4.8×` faster prefill) and `lightning_indexer_decode.comp` (`~10×` faster decode), strictly closer to pure-FP32 ground truth at 8K (`Mean KLD 0.0447` vs upstream `0.0482`).
  - **Fused `GET_ROWS+LIGHTNING_INDEXER` & `TOP_K_MASK+SPARSE_FA` (`1e1749fc4`)**: gathers F16 pooled keys directly from `kpool_cache.pooled` (`5×` less DRAM traffic) and emits sorted sparse indices in `O(n_top)` via 256-thread SLM bitonic sort (`SPARSE=2` zero-mask skip + head-major WG mapping), fusing 10/10 QSA layers with bit-exact 8K parity (`Same top p = 100.000%`).
  - **Built-in MTP speculation & memory layout**: probabilistic `draft-mtp` (`n-max=1`, `p-min=0`, `LLAMA_MTP_HEAD_ROWS=98304`, zero external draft file), `--cache-ram 0` to avoid dumping multi-GB 200K KV snapshots into host RAM, and lazy-mmap NVMe residency for the 10.73 GiB per-layer n-gram PLE table (`-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`).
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
   git -C llama.cpp checkout e41660482152b332a14bee05edb33c9589e355ca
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

## Lab Results (2026-12-05, Unmodified `lab/lab.py try --on endpoint`)

Run record: `data/lab-runs/intel-arc-b390-64gb.qwen4-35b-a3b.llama.cpp-vulkan-qwen4-35b-a3b-ud-q4-k-m-256k-arc-b390.256k.20261205T121254.json` (`log: sha256:47c195d725d385aa`, `launch_sha256: 3f1285e89f4aca1c81da7dafa637a150eb1b01925302f8bfba930958d5fe6905`).

| Gate / Metric | Result |
|---|---|
| `load` | **PASS** — healthy after `15s`, served `qwen4-35b-a3b` (`evidence/load.txt`) |
| `chat` | **PASS** — `"Red, yellow, blue..."`, finish `stop`, `37.47 tok/s` (`76.9%` MTP accept) |
| `reasoning` | **PASS** — `122` thinking chars, exact answer `"130"`, `42.10 tok/s` (`96.7%` MTP accept) |
| `tools` | **PASS** — `get_weather({"city":"Paris"})`, `112` thinking chars, exact code `"e07e28d2"`, finish `stop`, `37.51–38.67 tok/s` |
| `context` (256K window) | **PASS** — `213,582` prompt tokens in `317.2 s` (**`673 tok/s`** end-to-end; server prompt eval **`675.14 tok/s`**, decode **`34.00 tok/s` at 213K depth** with `92.3%` MTP accept), exact recall `"58213"` |
| `speed` (30 s uncapped window) | **PASS** — **`34.7 tok/s`** (`1,041` tokens in `30.0 s`, `counted: "tokenizer"`; full uncapped completion `1,894` client / `1,897` server tokens in `54.5 s` / `35.07 tok/s` server-side) |
| Vision check (64×64 red PNG, uncapped) | **PASS** — `"Red"`, finish `stop`, **`36.74 tok/s`** (`evidence/vision.json`) |
| Memory (1 Hz trace, `evidence/memwatch.csv`) | Peak GPU GTT **`36,252 MiB` (`35.40 GiB`)**, min `MemAvailable` **`14,421 MiB` (`14.08 GiB`)**, warm-cache `MemAvailable` drop `11,321 MiB` (`11.06 GiB`); `needs.host_ram_gb: 38`, `needs.disk_gb: 36.1`, `needs.fast_storage: "nvme"` |

## Vulkan Hill-Climb Summary (`llama-bench` & `llama-server`)

Measured on the same machine with unmodified `unsloth/Qwen4-35B-A3B-GGUF@85a51187` (`UD-Q4_K_M`, `f16` KV, `-fa 1 -b 4096 -ub 2048 -ot per_layer_token_embd=CPU`):

| Test | Baseline (`342400a15`) | Final (`e41660482`) | Speedup |
|---|---:|---:|---:|
| `llama-bench` `pp2048` (`d=0`) | `958.88` tok/s | **`1136.98 ± 5.92` tok/s** | **+18.6%** |
| `llama-bench` `tg128` (`d=0`) | `27.08` tok/s | **`28.40 ± 0.05` tok/s** | **+4.9%** |
| `llama-bench` `pp2048` (`d=16384`) | `324.56` tok/s | **`839.32` tok/s** | **2.59×** |
| `llama-bench` `tg128` (`d=16384`) | `25.30` tok/s | **`27.22 ± 0.22` tok/s** | **+7.6%** |
| `llama-bench` `pp2048` (`d=65536`) | `564.95` *(C1)* | **`835.84` tok/s** | **+48.0%** *(vs C1)* |
| `llama-bench` `tg64` (`d=65536`) | — | **`26.31` tok/s** | **93% of `d=0`** |
| `llama-bench` `pp2048` (`d=184320`) | — | **`749.30` tok/s** | **2.31× faster at 185K than baseline at 16K** |
| `llama-bench` `tg32` (`d=184320`) | — | **`22.53` tok/s** | plain decode before MTP |
| `llama-server` 4-task mean (`code/edit/math/prose`, 256K `f16` KV + vision) | `27.12` tok/s *(plain)* | **`38.57` tok/s** *(built-in `draft-mtp` `n=1`)* | **+42.2%** |

- Unit tests: `264/264` `test-backend-ops -o LIGHTNING_INDEXER` PASS; `534/534` `test-backend-ops -o TOP_K` PASS.
- Numerical parity: `lightning_indexer_xe.comp` matches pure-FP32 reference to `<= 6.2e-6` (`512/512` top-512 overlap) with lower 8K KLD against pure FP32 (`0.0447`, `Same top p 95.02%`) than upstream FP16-dot (`0.0482`, `94.75%`); Commit 5 fusions are bit-exact vs Commit 4 (`Same top p = 100.000%`, `RMS Δp = 0.000%`).

## Evidence Bundle

All artifacts under `evidence/` were captured during the acceptance run (`run-lab.sh`):
- `evidence/host.json` — kernel, Mesa/ANV versions, power profile, `llama.cpp` commit, pre-run `/proc/meminfo`
- `evidence/rendered-launch.txt` — exact launch command line + environment
- `evidence/load.txt` — health-check elapsed time (`healthy after 15s`)
- `evidence/lab-try.log` — `lab/lab.py try --on endpoint` output
- `evidence/server.log` — full `llama-server` timing & slot logs across all 6 gates + vision check
- `evidence/vision.json` — uncapped multimodal chat completion response (`"Red"`, `36.74 tok/s`)
- `evidence/memwatch.csv` & `evidence/memwatch-summary.txt` — 1 Hz `MemAvailable`, `drm-resident-gtt`, process RSS, and swap trace
