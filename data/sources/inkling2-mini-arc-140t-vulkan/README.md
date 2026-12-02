# Inkling-2-Mini on Intel Arc 140T 64 GB (Mesa Vulkan)

Validated 6/6 `lab.py` recipe for **Inkling-2-Mini** (26.4B looped MoE) on **Intel Core Ultra 9 285H + Arc 140T iGPU** (`8086:7d51`, Arrow Lake-P, 64 GB DDR5-6400, Linux `i915`, Mesa 26.0.8 Vulkan 1.4.341).

## Key Optimizations (7.92 -> 16.3 tok/s)

1. **Avoid slow Intel Vulkan quant fallbacks (`+61%`):** `ffn_down_exps` has inner dim `k=1152` (not divisible by 256), causing `Q4_K_S` to silently fall back to `q5_0` (~54 GFLOPS/s) and `Q4_K_M` to use `q8_0`/`q6_K` (~47 to 80 GFLOPS/s). Forcing `q4_K` + `ffn_down_exps=q4_0` hits 250 to 333 GFLOPS/s on Intel Arc Vulkan:
   ```bash
   llama-quantize --allow-requantize --output-tensor-type q4_K --tensor-type "ffn_down_exps=q4_0" \
     Inkling-2-Mini-Q4_K_M.gguf Inkling-2-Mini-Q4K-DOWN-Q40.gguf Q4_K_S 12
   ```
2. **Fused Inkling-2 Vulkan kernels (`Thotheris/llama.cpp@20fa6fdf`, commit `7803b4dd`):** Eliminates ~26 ms/token of tiny unfused ops across the 48 looped layers.
3. **AVX2 `VMOVNTDQA` + tail-filter sampling (`vmovntdqa-sampling.patch`):** Eliminates 12.5 ms/token of CPU sampling stall on uncached Write-Combining `Vulkan_Host` 201k-vocab logits (cutting sampling to 0.76 ms/token).

## Reproduce Build

```bash
git clone https://github.com/Thotheris/llama.cpp.git
cd llama.cpp
git checkout 20fa6fdf5f98dfe830db17acb2296699fd7bfb63
git apply /path/to/vmovntdqa-sampling.patch
cmake -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON
cmake --build build-vk --target llama-server -j
```

## Measured Results (`lab.py try --on endpoint`)

- **Gates:** `load chat reasoning tools context speed` (6/6 PASS)
- **Decode:** 16.3 tok/s (30s streamed window right after 55K cold prefill; 17.6 tok/s cold)
- **Prefill:** 83 tok/s (55K cold context gate)
- **KV pool:** 2 slots x 65,536 = 131,072 tokens (`--flash-attn off`)
