# Inkling-2-Mini (UD-Q3_K_XL, 128K) on Intel Arc B570 10 GB (Vulkan)

Validated recipe for **Intel Arc B570 10 GB** (PCI ID `8086:e20c`, Battlemage G21) + **AMD Ryzen 5 5600** + **32 GB DDR4-3200**.

## Build
Built `llama-server` from `ggml-org/llama.cpp@7b74cb92d67384373e87512f4ffd2dbef756b944` with `-DGGML_VULKAN=ON -DGGML_NATIVE=ON` on Linux (Mesa `vulkan-intel`).

Why `7b74cb92d673`:
- Includes Vulkan compact flash-attention bias for Inkling 2 Mini (`#32898`, `f89a243`), which shrinks the 128K compute buffer from >6.8 GiB OOM down to ~940 MiB at `-ub 256`.
- Includes in-place recurrent shortconv state reads (`#30139`, `7b74cb9`).
- Pinned right before `#28898` (`a386950`), which currently rejects `NVFP4` `.scale` tensors on `ggml-vulkan` and forces all 32 `NVFP4` MoE expert tensors onto CPU.

## Placement & Tuning
- **11 of 12 looped core blocks (`blk.6`–`blk.16`, executed 3× per token)** + all dense/attention/output weights + 128K `q4_0` KV cache live in VRAM.
- Remaining MoE experts (`blk.0`–`5`, `blk.17`–`23`) stay in system RAM via `-ot`.
- `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` and `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` add ~1.1 tok/s on Mesa ANV.

## Verification
All 6 gates passed via `python3 lab/lab.py try` (`evidence/lab-try.log`):
- `load`: pass
- `chat`: pass
- `reasoning`: pass
- `tools`: pass
- `context`: pass (92,351 tokens recalled at 128K context)
- `speed`: pass (**17.9 tok/s** decode, **64 tok/s** prefill at full-context gate; ~121–150 tok/s on 3.8K prompts)
