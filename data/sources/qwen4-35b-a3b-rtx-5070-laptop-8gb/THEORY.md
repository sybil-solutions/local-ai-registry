# Theoretical Ceilings — `Qwen4-35B-A3B` on `crosshair` (Mixed 4-Tier System)

## 1. Hardware Inventory & Measured Baselines (`crosshair`)

| Tier | Hardware | Role in Mixed Topology | Measured Bandwidth / Compute |
|---|---|---|---|
| **Tier 0 (Display)** | AMD Radeon 610M iGPU (512 MiB VRAM, RADV) | Owns 2560×1600@240Hz KDE Wayland compositor so dGPU keeps ~8.0 GiB clean VRAM | Off-limits to LLM compute (`dgpu-run`) |
| **Tier 1 (Hot Accelerator)** | NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB GDDR7, Blackwell `sm_120`, PCIe 5.0 x8/x16) | Dense GDN + QSA attention, shared experts, LM head, MTP draft block (`blk.40`), `q8_0` KV cache, and hot MoE GPU cache (`--moe-cache-mib`) | **335.62 GB/s** D2D copy (256 MiB)<br>**42.23 TFLOPS** FP16 (`4096³`), **40.68 TFLOPS** (`8192³`)<br>**28.40 GB/s** pinned PCIe H2D / **28.74 GB/s** D2H |
| **Tier 2 (Warm Compute)** | AMD Ryzen 9 8940HX (16C/32T Zen 5, 2×32 MiB L3, native `AVX-512` + `BF16` + `VNNI`) + 30 GiB DDR5 | Cold routed MoE experts (`-cmoe --moe-cache-cpu-share`) via `libggml-cpu-zen4.so`, plus page-cached Engram lookups | **38.40 GB/s** (8T) / **40.77 GB/s** (24T) DDR5 read |
| **Tier 3 (Backing Store)** | Samsung MZVL81T0HELB 1 TB NVMe (`/mnt/data`, unencrypted `ext4`, zero LUKS overhead) | `mmap` + `--lazy-mode on` backing for the 11.52 GB 20.5B Engram (`per_layer_token_embd.weight`) table | **56.5 kIOPS** (`4 KiB` O_DIRECT, 8T)<br>**1.48 GB/s** (`128 KiB` O_DIRECT) |

---

## 2. Model Tensor Anatomy (`unsloth/Qwen4-35B-A3B-GGUF@85a51187`, `UD-Q3_K_XL`)

- **Architecture:** 40 layers = $10 \times (3 \times \text{Gated DeltaNet} + 1 \times \text{Qwen Sparse Attention})$, 256 routed experts (top-8 active) + 1 shared expert per layer, 4-branch gated residual, 248,320 padded vocab, 1-layer built-in MTP head (`blk.40`), plus 20.5B Per-Layer N-gram Embedding (`per_layer_token_embd.weight`, $128 \times 160,003,584$).
- **Measured GGUF Tensor Sizes (`UD-Q3_K_XL` + `mmproj-F16`):**
  - Dense attention / GDN / shared experts / routers / norms: **2.020 GB** (GPU VRAM)
  - Token embedding + `output.weight` LM head: **0.417 GB** (GPU VRAM)
  - Built-in MTP draft layer (`blk.40`): **0.487 GB** (GPU VRAM)
  - Routed MoE experts (`blk.0..39.ffn_*_exps`): **16.140 GB** (Host DDR5 RAM + `--moe-cache-mib` GPU cache)
  - Per-layer Engram table (`shard 00002`, `IQ4_NL`): **11.520 GB** (`-ot per_layer_token_embd=CPU -lm mmap -lzm on` on `/mnt/data` NVMe)
  - Vision encoder (`mmproj-F16.gguf`): **0.899 GB** (`--no-mmproj-offload` in Host RAM by default, or GPU if VRAM permits)

---

## 3. KV Cache & 8,151 MiB VRAM Budget

Only **10 of the 40 layers** use Qwen Sparse Attention (2 KV heads, head_dim 256); the other 30 Gated DeltaNet layers hold fixed-size recurrent state independent of context length!
- **KV cache per token (`f16`):** $10 \times 2 \times 2 \times 256 \times 2\text{ B} = 20,480\text{ B/tok}$ (~**1.34 GB** at 64K, **2.68 GB** at 128K).
- **KV cache per token (`q8_0`):** ~10,880 B/tok (~**0.71 GB** at 64K, **1.43 GB** at 128K, plus 1 MTP layer KV ~0.14 GB).
- **VRAM Allocation at 64K (`q8_0` KV) / 128K (`q8_0` KV):**
  - Desktop baseline (Xwayland/kwin/Steam idle): ~**150 MiB**
  - Fixed GPU model weights (`dense + lm_head + mtp`): **2,924 MB** (~2,789 MiB)
  - Compute buffers + GDN recurrent state + CUDA context (`-b 2048 -ub 512`): ~**1,100 MiB**
  - `q8_0` KV cache + MTP KV: **~850 MiB** (at 64K) or **~1,550 MiB** (at 128K)
  - **Remaining VRAM for `--moe-cache-mib`:** **~2,800 MiB** (at 64K) or **~2,100 MiB** (at 128K), keeping ≥500 MiB safety margin!

---

## 4. Decode Ceiling Arithmetic (Memory-Bandwidth Bound across Tiers)

Per target verify step ($k$ MTP drafts, $k+1$ tokens verified simultaneously):
- **Active routed expert fraction:** $u(k) = 1 - (1 - 8/256)^{k+1}$
  - $k = 0$ (no MTP): $u(0) = 3.125\% \implies 16.14\text{ GB} \times 0.03125 = \mathbf{0.504\text{ GB}}$ read from routed experts.
  - $k = 1$ (1 MTP draft): $u(1) = 6.152\% \implies \mathbf{0.993\text{ GB}}$ read from routed experts.
  - $k = 2$ (2 MTP drafts): $u(2) = 9.085\% \implies \mathbf{1.466\text{ GB}}$ read from routed experts.
- **GPU bytes per step (excluding cached experts):**
  - Verify dense + LM head: $2.020 + 0.417 = \mathbf{2.437\text{ GB}}$
  - MTP draft per step: $k \times (0.487 + 0.417\text{ shared head}) \approx \mathbf{0.904\text{ GB}} \times k$ (or $0.487\text{ GB}$ if head stays in L2/shared).
  - GPU time at 335.6 GB/s:
    - $k=0$: $2.437 / 335.6 = \mathbf{7.26\text{ ms}}$
    - $k=1$: $(2.437 + 0.904) / 335.6 = \mathbf{9.95\text{ ms}}$
- **CPU / PCIe routed expert time (with ~15% GPU MoE cache hit rate $h \approx 0.15$ at 2.4 GiB cache):**
  - Cold expert bytes in DDR5: $(1 - h) \times B_{\text{exp}}(k)$
  - At $38.4\text{ GB/s}$ Zen 5 DDR5 read bandwidth:
    - $k=0$: $(0.85 \times 0.504\text{ GB}) / 38.4\text{ GB/s} = \mathbf{11.16\text{ ms}}$ (CPU) + $0.076 / 335.6 = 0.23\text{ ms}$ (GPU cache)
    - $k=1$: $(0.85 \times 0.993\text{ GB}) / 38.4\text{ GB/s} = \mathbf{21.98\text{ ms}}$ (CPU)
  - *Crucial insight on `--moe-cache-cpu-share`:* Because PCIe 5.0 pinned H2D is **28.4 GB/s** and Zen 5 AVX-512 DDR5 read is **38.4 GB/s**, splitting cache misses between CPU AVX-512 execution (`--moe-cache-cpu-share 0.5..1.0`) vs PCIe H2D upload (`0.0..0.5`) can overlap PCIe transfers or keep the CPU from bottlenecking! We will sweep `--moe-cache-cpu-share` (`0.0`, `0.5`, `0.75`, `1.0`) empirically.
- **Engram lookup cost:** 16 rows $\times$ ~4 KB = ~64 KB per token.
  - Warm in Linux RAM page cache: $< 0.01\text{ ms}$.
  - Cold 4K NVMe read at 56.5 kIOPS (parallel) / 9.7 kIOPS (serial): $0.3\text{–}1.6\text{ ms}$ on initial uncached tokens, rapidly warming into spare DDR5 page cache.

### Practical C1 Decode Ceilings (`UD-Q3_K_XL`)

| Mode | Step Time Floor (GPU + Zen 5 DDR5 serial) | Expected Acceptance $a$ | Theoretical Ceiling (`tok/s`) | Practical Target (65–80% eff.) |
|---|---:|---:|---:|---:|
| **No MTP ($k=0$)** | $7.3 + 11.2 = 18.5\text{ ms}$ | $1.00$ | **54.1 tok/s** | **35 – 44 tok/s** |
| **MTP depth 1 ($k=1$)** | $10.0 + 22.0 = 32.0\text{ ms}$ | $1.75$ | **54.7 tok/s** *(up to **68 tok/s** if PCIe H2D + CPU overlap)* | **38 – 50 tok/s** |
| **MTP depth 2 ($k=2$)** | $12.7 + 32.5 = 45.2\text{ ms}$ | $2.25$ | **49.8 tok/s** | **33 – 43 tok/s** |

*(Compare to RTX 2070 SUPER 8 GB in PR #629 at **29.5 tok/s** @ 32K and **17.2 tok/s** @ 56K: `crosshair`'s GDDR7 + PCIe 5.0 + Zen 5 AVX-512 gives a substantially higher ceiling even at 64K–128K!)*

---

## 5. Prefill Ceiling Arithmetic (Hybrid GPU + Host Expert Streaming)

During prefill (`-ub 512`), all 512 tokens touch almost all 256 experts per layer:
- **Case A (Host experts run on Zen 5 CPU):** 16.14 GB of expert weights read per 512-token ubatch on DDR5 (38.4 GB/s) $\implies 420\text{ ms}$ per 512 tokens $\implies$ **~1,219 tok/s** DDR5 bandwidth ceiling (practical ~500–850 tok/s).
- **Case B (Host experts streamed over PCIe 5.0 to RTX 5070 CUDA):** 16.14 GB over 28.4 GB/s pinned H2D $\implies 568\text{ ms}$ per 512 tokens $\implies$ **~901 tok/s** PCIe ceiling, computed at 42 TFLOPS on Tensor Cores.
- **Dense + QSA Attention on RTX 5070:** $2 \times 1.2\text{B active dense} = 2.4\text{ GFLOPs/tok} \implies >8,000\text{ tok/s}$ on GPU; bottleneck is strictly MoE expert streaming/execution during `-ub` batches. Tuning `-b` (`1024..4096`), `-ub` (`256..1024`), and `--no-repack` / `--moe-cache-cpu-share` will determine whether CPU AVX-512 or PCIe 5.0 streaming wins prefill!
