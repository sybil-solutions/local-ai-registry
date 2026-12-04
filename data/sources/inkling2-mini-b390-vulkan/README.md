# Inkling-2-Mini on Intel Arc B390 / 64 GB unified memory (`llama.cpp` Vulkan)

Owner-run recipe package for **Inkling-2-Mini** (`lmstudio-community/Inkling-2-Mini-GGUF` · `Q4_K_M` + `BF16` vision projector) on **Intel Arc B390 (Panther Lake / Xe3, 64 GB unified LPDDR5X)** served natively on the host by a Vulkan-tuned `llama.cpp` fork at a **262,144-token** context with `q8_0` KV cache.

## Machine

| Part | Value |
|---|---|
| Card | Intel Arc B390 (Core Ultra X7 358H, Panther Lake / Xe3, 12 Xe3 cores, 64 GB unified LPDDR5X) |
| Host OS / Kernel | Omarchy (Arch Linux, `7.2.15-1-omarchy`, `x86_64`) |
| Mesa / Vulkan | `mesa 1:26.2.5-1`, `vulkan-intel 1:26.2.5-1` (ANV) |
| Power profile | `performance` |
| Runtime | Native host `llama-server` (`system_fingerprint: b12868-94b31f9ba`) |

## Engine & Weights

- **Engine:** `llama-server` built from [`synacktic/llama.cpp`](https://github.com/synacktic/llama.cpp/tree/94b31f9ba5a003eb564029ffaf9112e57a166367) branch `inkling2-b390-vulkan`, commit `94b31f9ba5a003eb564029ffaf9112e57a166367` (an optional Arch Linux Vulkan container recipe is also provided in `.devops/intel-b390-vulkan.Dockerfile`):
  - Native indexed relative-position bias & per-token sinks in Vulkan flash attention (eliminates the multi-GB dense per-head bias buffer and CPU fallback at long context).
  - Split-K lane decode over `q8_0` KV (`flash_attn_decode_kq.comp`) + vectorized `dequant_q8_0` prefill (halves 256K global KV memory to ~4.6 GiB while keeping deep-context decode fast).
  - Inkling-2 graph/shader fusions (`DEPTH_MIX`, `CONV_STEP` + in-place state update, `loop_ctrl_down_f16`, `loop_ctrl_gain_mix_f16`, `l2_norm_sg_f32`, `SITU`, `MUL_MAT_ID+MUL`, specialized `topk_moe`, hoisted K-quant/Q5_0/Q8_0 MMVQ).
  - Load-time Inkling-2 auto-folding (`fold=1` + F16 loop controllers) so unmodified official Hugging Face GGUFs hit all fused kernels with zero disk preprocessing (`LLAMA_INK_NO_AUTOFOLD=1` disables it for parity verification).
- **Weights:** `lmstudio-community/Inkling-2-Mini-GGUF@23c938b028945d4b0fa9f71fb603b5cd1a683e71` (K-quant/Q5_0/Q8_0 throughout, avoiding NVFP4 software dequant on Mesa 26.2 ANV):
  - `Inkling-2-Mini-Q4_K_M.gguf` — `17,478,094,048` bytes, SHA-256 `dac3702abcb5684cbcb1fbd148d94b2d531283be974630ac61964d194db483de`
  - `mmproj-Inkling-2-Mini-BF16.gguf` — `641,805,888` bytes, SHA-256 `45fc9cdc581dbf1adfe908ad936bcade13c53a5a47c27caaae83322902c87a6e`

## Reproduce

1. Download and verify pinned weights:
   ```bash
   bash data/sources/inkling2-mini-b390-vulkan/tools/download-weights.sh ~/models/Inkling-2-Mini-GGUF-23c938b0
   ```
2. Clone and build `llama-server` from the pinned commit:
   ```bash
   git clone https://github.com/synacktic/llama.cpp.git
   git -C llama.cpp checkout 94b31f9ba5a003eb564029ffaf9112e57a166367
   cmake -S llama.cpp -B llama.cpp/build -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
     -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
     -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
     -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
   cmake --build llama.cpp/build --target llama-server -j"$(nproc)"
   ```
3. Run the server + unmodified `lab/lab.py try --on endpoint` + uncapped vision & 1 Hz memory capture:
   ```bash
   MODELS_DIR=~/models/Inkling-2-Mini-GGUF-23c938b0 \
     LLAMA_DIR="$PWD/llama.cpp" \
     bash data/sources/inkling2-mini-b390-vulkan/tools/run-lab.sh
   ```
4. Regenerate catalog & validate:
   ```bash
   make all && make check
   ```

## Lab Results (2026-12-03, Unmodified `lab/lab.py try --on endpoint`)

Run record: `data/lab-runs/intel-arc-b390-64gb.inkling-2-mini.llama.cpp-vulkan-inkling-2-mini-q4-k-m-256k-arc-b390.256k.20261203T044812.json` (`log: sha256:31933333586f6a36`, `launch_sha256: 65072160ecdb8a553e631890de5fa7a2c0ba4582530a2bf06494946729b440b8`).

| Gate / Metric | Result |
|---|---|
| `load` | **PASS** — healthy after `10s`, served `inkling-2-mini` (`evidence/load.txt`) |
| `chat` | **PASS** — `"red, yellow, blue"`, finish `stop` |
| `reasoning` | **PASS** — `442` thinking chars, exact answer `"130"` |
| `tools` | **PASS** — `get_weather({"city":"Paris"})`, `733` thinking chars, reply `"Paris is overcast at 17°C. The code it returned is: c84350b7"`, finish `stop` |
| `context` (256K window) | **PASS** — `184,730` prompt tokens in `567.9 s` (**`325 tok/s`** end-to-end; server prompt eval `336.63 tok/s`, decode `13.37 tok/s` at 185K depth), exact recall `"58213"` |
| `speed` (30 s uncapped window) | **PASS** — **`25.0 tok/s`** (`751` tokens in `30.0 s`, `counted: "tokenizer"`; full uncapped completion `3,707` tokens in `155.3 s`) |
| Vision check (64×64 red PNG, uncapped) | **PASS** — `"Red"`, finish `stop`, `25.18 tok/s` (`evidence/vision.json`) |
| Memory (1 Hz trace, `evidence/memwatch.csv`) | Peak GPU GTT **`26,344 MiB` (`25.73 GiB`)**, peak process RSS `3,898 MiB` (`3.81 GiB`), warm-cache `MemAvailable` drop `16,056 MiB` (`15.68 GiB`), min `MemAvailable` `21,448 MiB` (`20.95 GiB`); `needs.host_ram_gb: 26` |

## Auto-Fold Parity & `llama-bench` Verification

Measured on the same machine and commit (`94b31f9ba5a003eb564029ffaf9112e57a166367`) with unmodified `Inkling-2-Mini-Q4_K_M.gguf` (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024`, `GGML_VK_MAX_NODES_PER_SUBMIT=500`):

| Test | `LLAMA_INK_NO_AUTOFOLD=1` | Auto-fold ON (default) | Delta |
|---|---:|---:|---:|
| `llama-bench` `pp1024` (`d=0`) | `585.35 ± 4.89` tok/s | **`635.76 ± 3.19` tok/s** | **+8.6%** |
| `llama-bench` `tg128` (`d=0`) | `23.77 ± 0.03` tok/s | **`25.47 ± 0.17` tok/s** | **+7.2%** |
| `llama-bench` `pp1024` (`d=32768`) | — | **`349.70 ± 21.33` tok/s** | — |
| `llama-bench` `tg128` (`d=32768`) | — | **`22.40 ± 0.16` tok/s** | — |
| `llama-perplexity` (33 chunks, `c=2048`) | `2.6395 ± 0.02804` (`3.59 s/pass`) | **`2.6412 ± 0.02807`** (`3.24 s/pass`) | `+0.06σ` (`+10.8%` speed) |

## Comparison vs. Existing B390 SGLang-XPU Recipe

| Metric | Existing SGLang-XPU (#463) | This `llama.cpp` Vulkan Recipe |
|---|---:|---:|
| Weights / KV | Native NVFP4 + MXFP8 + INT8/BF16, `fp8_e4m3` KV | `Q4_K_M` GGUF + `BF16` mmproj, `q8_0` KV |
| Context / Vision | 256K / Yes (4 slots) | 256K / Yes (1 slot) |
| Startup time | 45 s | **10 s** (4.5× faster) |
| Lab Decode (`speed`) | 18.8 tok/s | **25.0 tok/s** (+33%) |
| Lab Prefill (`context`, 184,730 tok) | 265 tok/s (`696.7 s`) | **325 tok/s** (`567.9 s`, +23%) |
| Memory footprint (`needs.host_ram_gb`) | 44.9 GiB peak (`50`) | **25.73 GiB GTT** (`26`) |

## Evidence Bundle

All artifacts under `evidence/` were captured during the acceptance run (`run-lab.sh`):
- `evidence/host.json` — kernel, Mesa/ANV versions, power profile, `llama.cpp` commit, pre-run `/proc/meminfo`
- `evidence/rendered-launch.txt` — exact launch command line + environment
- `evidence/load.txt` — health-check elapsed time (`healthy after 10s`)
- `evidence/lab-try.log` — `lab/lab.py try --on endpoint` output
- `evidence/server.log` — full `llama-server` timing & slot logs across all 6 gates + vision check
- `evidence/vision.json` — uncapped multimodal chat completion response
- `evidence/memwatch.csv` & `evidence/memwatch-summary.txt` — 1 Hz `MemAvailable`, `drm-total-gtt`, process RSS, and swap trace
