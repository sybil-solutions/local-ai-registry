# Qwen4-35B-A3B on one RTX 5090 32 GB (Siphon, NVFP4 + bundled MTP + Vision, 512K)

Owner run on RTX 5090 32 GB (`sm_120a`), 2026-12-26.

| | |
| --- | --- |
| Card | NVIDIA GeForce RTX 5090 32 GB (`sm_120a`, 32,607 MiB total, driver 620.85.02, 600 W limit, 36 MiB idle Wayland compositor) |
| Host | AMD Ryzen 9 9950X3D (16 cores / 32 threads), 123 GiB RAM, local NVMe SSD |
| Engine | [Siphon](https://github.com/hxyulin/siphon-engine) at `561f520c93852fe58848ebc0ed7d6b4dbd47f2dc` (`siphon 0.3.1`), Laminar JIT kernels at `hxyulin/laminar@563a2d781cfb49d70baf3b5bceba5949d3cb2dcb` (0 B register spills), native Rust + CUDA binary `target/release/siphon` (`sha256: c51af9514c3eae987790be8fd192a7b680ef4eceb32bf72fb68bb5906e6dbe69`), zero Python at runtime |
| Weights | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) at `b5e5f103d0413640b83981af5b9cb932fd0e6d53` (36 files, 46.92 GB / 43.70 GiB: ModelOpt NVFP4 routed experts, dense projections, FP8 n-gram PLE table, vision tower, and bundled MTP head) |
| Launch | `registry/launches/siphon-qwen4-35b-a3b-512k-rtx-5090-32gb.json` (`kind: "host"`) |

## Architecture & Configuration

- **100% GPU-resident weights & KV (`--weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp16 --indexer fp8 --vision --context 524288`):** all 40 language layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), 256 routed experts, vision tower, FP16 GDN recurrent state, FP8 QSA sparse indexer, and the full 524,288-token FP8 KV cache reside in VRAM (`29,129 MiB` peak / `3.03 GiB` VRAM free after warmup).
- **Host memory & storage (`--ple mmap`):** the 20.85 GiB FP8 n-gram PLE table stays memory-mapped from NVMe, and the 8 GiB host prefix cache is allocated on demand. Measured `MemAvailable` drop across the entire 6-gate run was **7.89 GiB (8.48 GB)** (`needs.host_ram_gb: 9.0`).
- **Lossless speculation:** uses the checkpoint's bundled adaptive MTP head + 3-tier prompt lookup with exact target-distribution verification.
- **Optional 1M context mode:** switching `--kv fp8 --context 524288` to `--kv fp8-host --context 1048576` supports the model's full 1,048,576-token window on the same card (also verified 6/6 on the same build: `584.5 tok/s` decode, `884,701`-token needle recalled `58213` in `211.6 s` = `4,181 tok/s`, `26.59 GB` host RAM drop, `7.57 GiB` VRAM free). This recipe publishes the 512K all-GPU profile for maximum prefill throughput (`23,111 tok/s`) and low host RAM (`8.48 GB`).

## Registry Proof Run (`lab.py try --on endpoint`)

Run record: `lab/runs/rtx-5090-32gb.qwen4-35b-a3b.siphon-qwen4-35b-a3b-512k-rtx-5090-32gb.512k.20261226T182857.9rgga87u.json`.

| Gate | Result |
| --- | --- |
| `load` | `/v1/models` lists `qwen4-35b-a3b` (`max_model_len: 524287`, loaded in 4.4 s, 3.03 / 31.40 GiB VRAM free) |
| `chat` | `"Red, Green, Blue ..."` (`stop`, 645.3 tok/s, 3.00 tok/round) |
| `reasoning` | `"130"`, 114 thinking chars (`stop`, 869.6 tok/s, 3.80 tok/round) |
| `tools` | `get_weather {"city":"Paris"}` → echoed random code `affbba78` (`calls_again: 0`, 710.9 / 771.7 tok/s, prefix cache hit 165/239) |
| `context` | `436,803` cold unique-filler tokens → recalled `"58213"` in `18.9 s` (**23,111 tok/s** prefill, 307.9 tok/s decode at 436K context) |
| `speed` | **497.0 tok/s** (`1,436` tokens in `2.9 s`, `counted: "tokenizer"` via `/v1/token/encode`, 1.84 tok/round on sampled temperature 0.8 creative prose) |

Immediately after the 6 gates on the same live server instance, a multimodal smoke request (`evidence/vision-smoke.json`, 64×64 red PNG via `image_url`) encoded in `8 ms` and replied `"Red"` at `698.5 tok/s`.

## Files

- `evidence/lab-try.log`: `lab.py try --on endpoint` output.
- `evidence/server.log`: complete server log from startup through all 6 gates and vision smoke test (home path written `~`).
- `evidence/rendered-launch.json`: `lab.py render` output for the recipe.
- `evidence/vision-smoke.json`: multimodal image-input verification response on the same server instance.
