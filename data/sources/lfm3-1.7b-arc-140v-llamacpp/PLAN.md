# LFM3-1.7B on Intel Arc 140V: llama.cpp Vulkan

Machine: Core Ultra 7 258V, Arc 140V iGPU (Xe2), 32 GB LPDDR5X-8533 shared, ~136 GB/s. AC power, `balanced`
profile (not changed). Engine: `ghcr.io/ggml-org/llama.cpp@sha256:625192ea…` (server-vulkan, b12973, `59b716523`).
Weights: `LiquidAI/LFM3-1.7B-GGUF` @ `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`, `LFM3-1.7B-QAD-Q4_0.gguf`
(the quantization-aware checkpoint, the fastest file on the other cards' LFM3 recipes), sha256 matches the LFS oid.

## Log

### 2026-12-09, backend (`llama bench`, `-ngl 999 -fa 1`, 3 reps)

| Backend | pp2048 | tg128 |
|---|---:|---:|
| **Vulkan b12973** | **2,427 ± 24** | **73.0 ± 1.4** |
| SYCL b12767 (`server-intel`, the Nemotron launch's image) | 1,210 ± 8 | 67.8 ± 8.2 |

Vulkan.

### 2026-12-09, KV cache type (Vulkan, tg128, 3 reps)

| K / V | depth 0 | depth 32K |
|---|---:|---:|
| **f16 / f16** | **69.9 ± 4.5** | 38.7 ± 0.9 |
| f16 / q8_0 | 57.0 ± 0.3 | 41.4 ± 0.0 |
| q8_0 / f16 | 64.5 ± 7.1 | 49.7 ± 2.6 |
| q8_0 / q8_0 | 59.0 ± 2.2 | 35.9 ± 4.6 |

f16: fastest at short depth, the rest inside noise at 32K. Memory is not the limit (the whole server peaked at
7.7 GiB GPU memory system-wide at 256K).

### 2026-12-09, lab gates at 256K (`gates.sh`): all six passed

- load, chat, reasoning, tools, context (needle `58213` in a 184,722-token prompt; 562 s for the request,
  ~344 tok/s prefill overall), speed.
- speed: 46.5 tok/s over the first 30 s of the story (thinking on).
- Memory over the run: lowest headroom 9.0 GB.

Evidence: `lab/runs/intel-arc-140v-32gb.lfm3-1.7b.llama.cpp-vulkan-lfm3-1.7b-qad-q4-0-256k-arc-140v.256k.20261209T084913.json`.

### 2026-12-09, why the gate reads below `llama bench`

Short server requests (thinking off, 600 tokens) decode at 52-70 tok/s on the first request after a start and
settle at ~48-55. The iGPU clock, sampled every 2 s during a sustained `llama bench -n 512`, starts at 1,950 MHz
and holds ~1,300 MHz after ~10 s at 70 °C: the `balanced` package power limit, not heat. The gate's 30 s window
measures the sustained clock. `--ctx-size 8192` and greedy sampling (`--repeat-penalty 1.0 --top-k 1`) changed
nothing beyond that noise.

## STATUS

Done: QAD-Q4_0, Vulkan, f16 KV, 262,144-token window, one slot, Liquid's general sampling
(`registry/launches/llama.cpp-vulkan-lfm3-1.7b-qad-q4-0-256k-arc-140v.json`), 46.5 tok/s on `balanced`.

Not done: a gate run on the `performance` profile. Quality is measured only by the gates.
