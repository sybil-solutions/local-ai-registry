# Theoretical Ceilings — Qwen4-35B-A3B-INT4-W4A16 on 3× RTX 3060 (PP=3)

Generated: 2026-12-09 | Harness: `inference-optimisation` skill (`scripts/ceiling.py`)

## 1. Machine Inventory & Measured Hardware Performance

- **CPU / Host RAM:** Intel Core i9-7900X (10C/20T, 44 PCIe 3.0 lanes), 125 GiB quad-channel DDR4
- **GPUs:** 3× NVIDIA GeForce RTX 3060 12 GB LHR (`sm_86`, 170W TDP, 360 GB/s spec), BAR1-P2P unlocked (`3×3 OK`, `10.26 GB/s` 0↔1, `6.59/5.19 GB/s` with GPU 2 display)
- **Driver / Engine:** NVIDIA Open 620.73.04 (BAR1-P2P patched), Linux `7.3.6-11-omarchy`, `vLLM 0.35.0rc1.dev589+g650396c3f`
- **Model:** `Avesed/Qwen4-35B-A3B-INT4-W4A16` (rev `88422176`, AWQ INT4 g32 routed experts + BF16 dense/QSA/GDN/MTP + official 20.5 GB FP8 PLE in pinned DDR4 host RAM)

Measured with PyTorch device-to-device 1 GiB copy and BF16 `4096³` / `8192³` GEMM (idle host):

| GPU | Role | Measured Copy BW | BF16 `4096³` | BF16 `8192³` | Temp / Clocks |
|---|---|---:|---:|---:|---|
| GPU 0 | Headless (`x16`, PP0) | **332.9 GB/s** | 25.9 TFLOPS | **26.8 TFLOPS** | 36°C, 1777/7501 MHz |
| GPU 1 | Headless (`x16`, PP2) | **332.9 GB/s** | 25.9 TFLOPS | **27.2 TFLOPS** | 47°C, 1777/7301 MHz |
| GPU 2 | Hyprland Display (`x8`, PP1) | **324.5 GB/s** | 25.2 TFLOPS | **27.0 TFLOPS** | 33°C, 1950/7501 MHz |

- **Effective single-stream (`c=1`) decode bandwidth (`PP=3` serial stages):** **`330.0 GB/s`**
- **Effective pipelined prefill compute (`PP=3` chunked across 3 cards):** **`81.0 TFLOPS` peak** (`40.5 TFLOPS` practical @ 50% MFU)

## 2. Exact Checkpoint Tensor Breakdown (Measured from Safetensors Headers)

| Component | Precision | Disk Size | Active / Target Step |
|---|---|---:|---:|
| Routed MoE experts (40L × 256, top-8) | INT4 sym g32 | 18.120 GB | 0.566 GB |
| Dense Gated DeltaNet (30L) | BF16 | 2.023 GB | 2.023 GB |
| Dense QSA + Indexer (10L) | BF16 | 0.571 GB | 0.571 GB |
| Shared expert, router, hyper-conn, norms | BF16 | 1.022 GB | 1.022 GB |
| `lm_head` (248,320 × 2048) | BF16 | **1.017 GB** | **1.017 GB** |
| `embed_tokens` | BF16 | 1.017 GB | ~0 GB (row lookup) |
| **Target step total (`B_target`, short ctx)** | — | **23.770 GB** (excl. vision/PLE/MTP) | **5.199 GB / tok** |
| PLE / Engram table (20.5B) | FP8 E4M3 (Host RAM) | 20.480 GB | ~KB/tok over PCIe UVA |
| MTP layer (1L experts + dense) | BF16 | 1.718 GB | 0.157 GB (+ **1.017 GB `lm_head`** = **1.174 GB / draft**) |
| Vision tower (dropped via `--language-model-only`) | BF16 | 0.893 GB | 0 GB |

## 3. Practical Ceilings (`ceiling.py`)

### Single-User Decode (`c=1`, `PP=3` = `330.0 GB/s` effective)

| Mode | Drafts (`k`) | Assumed Accept (`a`) | 4K Ceiling | 16K Ceiling | 32K Ceiling | 64K Ceiling |
|---|---:|---:|---:|---:|---:|---:|
| No MTP | 0 | 1.00 | **63 tok/s** | 61 tok/s | 60 tok/s | 56 tok/s |
| **MTP `K=1`** | **1** | **1.65–1.80** | **78–85 tok/s** | 77–84 tok/s | 75–82 tok/s | 72–78 tok/s |
| **MTP `K=2` (prose)** | **2** | **1.81** | **69 tok/s** | 68 tok/s | 67 tok/s | 64 tok/s |
| **MTP `K=2` (code)** | **2** | **2.30** | **88 tok/s** | 86 tok/s | 85 tok/s | 82 tok/s |
| MTP `K=3` | 3 | 2.50 | 80 tok/s | 79 tok/s | 77 tok/s | 75 tok/s |

**Key Theoretical Insight:** The unpruned BF16 `lm_head` (`1.017 GB`) accounts for **87% of every MTP draft step** (`1.017 / 1.174 GB`) and **20% of the target pass**. Consequently:
- Every extra draft step costs `+1.174 GB` + `+0.53 GB` extra expert union reads.
- On mixed prose/chat workloads (`a ≈ 1.7–1.8`), **`MTP K=1` has a higher theoretical ceiling than `MTP K=2`** (`78–85` vs `69 tok/s`)!
- Going beyond `~85–90 tok/s` single-user on `PP=3` is **physically impossible without**: (a) draft `lm_head` vocab pruning, (b) quantizing BF16 dense layers + `lm_head` to INT4/INT8, or (c) `TP=2` (`666 GB/s` BW — blocked by `22.6 GiB` BF16+INT4 GPU weight footprint on 2× 12 GB cards).

### Prefill & KV Ceilings
- **Pipelined 3-GPU Prefill (`81 TFLOPS` peak × 50% MFU):** ~`5,100 tok/s` @ 4K, ~`4,530 tok/s` @ 16K, ~`3,940 tok/s` @ 32K, ~`3,120 tok/s` @ 64K.
- **QSA KV Cache (10 layers × 2 KV heads × 256 dim):**
  - FP8 KV: `10,240 B/tok` → **`0.67 GB` per 64K stream** (plus indexer cache + GDN fixed state).
  - BF16 KV: `20,480 B/tok` → **`1.34 GB` per 64K stream** (enables Ampere fused QSA prepare kernel).
- **Memory Cap:** `34.5 GiB` total across all 3× RTX 3060s (preserving `≥1.0 GiB` display headroom on GPU 2 under Hyprland).
