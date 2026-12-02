# Inkling 2 Mini on one RX 9070 XT 16 GB (llama.cpp Vulkan, GSQ-RCO IQ3_S + DSpark, 128K, text and vision)

Owner run on Parth Thakre's machine, 2026-12-02.

| | |
|---|---|
| Card | AMD Radeon RX 9070 XT 16 GB (gfx1201, Navi 48), also driving the desktop (~1 GiB) |
| Host | Ryzen 7 9700X, 32 GB DDR5, Fedora 45, kernel 7.3.6, podman |
| Engine | `ghcr.io/ggml-org/llama.cpp@sha256:ed4391b3…` (`server-vulkan`, b12921, `08dc1ce`), Mesa RADV 26.0.8 inside the image |
| Weights | `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF@f0da1097`: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (sha256 `8a351537…`) and `dspark-Inkling-2-Mini-Q8_0.gguf` (sha256 `7cca0010…`), both checked against the Hub LFS hashes; the vision launch adds `mmproj-Inkling-2-Mini-BF16.gguf` from the same revision |
| Launches | text: `registry/launches/llama.cpp-vulkan-inkling-2-mini-gsq-rco-iq3-s-dspark-128k-rx-9070-xt.json`; vision: `…-dspark-vision-128k-rx-9070-xt.json` (same arguments plus `--mmproj … --no-mmproj-offload`) |

## Lab result: text

`lab.py try … --on endpoint` against the container started by `tools/run-container.sh`, which takes the image, args and
shm from `lab.py`'s own rendering and passes only the card's render node. All six gates passed
(`evidence/lab-try.log`; record `lab/runs/rx-9070-xt-16gb.inkling-2-mini.…128k.20261202T172445.json`).

| | |
|---|---|
| decode (speed gate) | 41.5 tok/s, 1,245 tokens in the 30 s window |
| context gate | `58213` from a 91,890-token prompt, 75.8 s |
| prefill in the recipe | 1,212 tok/s (server's own count: 1,256 tok/s) |
| peak device memory | 15,214 MiB of 16,304 MiB, desktop included (`evidence/memwatch.csv`, sysfs) |
| host RAM | MemAvailable never fell below 23.4 GB |

The speed gate's story prompt gets little from the drafter (21% acceptance). On code it does:
an LRU-cache-plus-tests prompt decoded at 57.5 tok/s with DSpark and 44.2 tok/s without (same build, 2,000 tokens).

A first passing run (decode 40.4, prefill 1,200) was discarded because the launch's `setup` text quoted a memory figure from
the host-binary sweep; it now quotes the container's measured peak, and the run above is against that launch.

## Lab result: vision

Same container, same arguments plus the projector, which runs on the CPU (`--no-mmproj-offload`). Run with
`tools/run-vision.sh`, which also samples llama-server's own VRAM from amdgpu fdinfo (`tools/procvram.sh`) so the
figure does not move with the desktop, and sends two images through the endpoint (`tools/vision/`). All six gates
passed (`evidence/vision/`; record `data/lab-runs/…dspark-vision-128k-rx-9070-xt.128k.20261202T190523.json`).

| | |
|---|---|
| decode (speed gate) | 45.9 tok/s |
| context gate | `58213` from a 91,890-token prompt |
| prefill in the recipe | 1,184 tok/s |
| llama-server's own VRAM peak | 14,365 MiB (fdinfo) |
| device peak | 16,029 of 16,304 MiB; the desktop held ~1.66 GiB during this run |
| image, 640x360 (184 prompt tokens) | `4729, red circle and blue square`, 2.8 s end to end |
| image, 1920x1080 (1,336 prompt tokens) | `4729, a red circle and a blue square`, 9.1 s end to end |

The recipe is the third run of these arguments. The first two (`decode 41.1 / 41.8`, `prefill 1,162 / 1,067`, server
peak 14,365 / 14,407 MiB, both images right) are where the `setup` text's figures come from; changing that text changes
`launch_sha256`, so the recorded run is the one after it.

How vision was fitted (host b12927 Vulkan binaries, 128K gate replay, `tools/bench.py`):

| layout | prefill | decode story / code | 1080p image | what it adds on the card |
|---|---|---|---|---|
| text only (shipped launch) | 1,182 | 41.3 / 70.2 | | (server ~14,270 MiB in the container run) |
| projector on GPU | 1,043 | 40.1 / 65.2 | 2.5 s | 612 MiB of projector weights plus its compute buffer; device peak 15.73-15.88 GiB |
| projector on GPU, experts of blocks 0-1 in RAM | 1,029 | 39.6 / 58.8 | 2.9 s | the same, less 435 MiB of experts (`-lv 4` buffer sizes) |
| **projector on CPU** | **1,156** | **39.9 / 64.9** | **7.6 s** | **almost nothing: server peak 14,365 MiB** |

Putting experts in RAM costs per block, not per byte: in an A/B on the hill-climb harness (median of 6 decodes,
controls between candidates) 1, 2 and 4 outer blocks cost 10%, 12% and 26% of decode, 1.1-1.75 ms per block per token,
about 4x what the bytes alone predict (each block is a GPU-CPU round trip). The projector on the CPU costs a few
seconds per large image and nothing per token, so it wins for chat and agent use.

## How the settings were chosen

Each row: official llama.cpp **b12927** release binaries on the host (ROCm 7.2 from Fedora / Mesa 26.2.7 RADV), 131,072
context, a replay of the lab's context prompt with a unique salt (101-115k tokens), then the lab's story prompt.
Prefill is prompt tokens over the whole request; memory is the device peak including the desktop. `tools/serve.sh` and
`tools/bench.py` are the scripts.

| backend | KV | ubatch | DSpark | vision | prefill tok/s | decode tok/s | peak GiB |
|---|---|---|---|---|---|---|---|
| ROCm (HIP) | q8_0 | 512 | yes | | 814 | 51.3 | 15.74 |
| ROCm | q8_0 | 1024 / 2048 | yes | | out of memory (compute buffer) | | |
| ROCm | q8_0 | 512 | | | 751 | 50.9 | 14.55 |
| ROCm | q8_0 | 2048 | | | 742 | 44.2 | 15.83 |
| ROCm | f16 | 512 | | | 768 | 51.7 | 15.53 |
| Vulkan | q8_0 | 512 | | | 1,119 | 44.7 | 13.67 |
| Vulkan | f16 | 512 | | | 1,111 | 45.4 | 15.22 |
| Vulkan | q8_0 | 1024 | | | 1,115 | 44.4 | 15.00 |
| **Vulkan** | **q8_0** | **512** | **yes** | | **1,240** | **44.1** | **15.44** |
| Vulkan | q8_0 | 512 | yes | yes | 1,127 | 42.6 | 15.73 |
| Vulkan | q8_0 | 512 | | yes | 1,138 | 44.0 | 15.09 |

- Prefill at this depth is attention-bound. A bigger ubatch does not help on either backend, and HIP's flash attention
  falls from ~1,650 tok/s at 6k to ~770 averaged over 110k. RADV holds ~1,100-1,250.
- HIP decodes faster without a drafter (51 vs 45 tok/s), but its prefill is about 35% lower, so Vulkan was chosen.
- Vision with DSpark and the projector on the GPU peaks at 15.73 GiB of 15.92 with the desktop running, too close to
  submit. The vision launch keeps the projector on the CPU instead (above).

## Files

- `evidence/lab-try.log`, `evidence/server.log`: the lab run and the container's log for it.
- `evidence/rendered-launch.json`: `lab.py render` of the recipe.
- `evidence/memwatch.csv`: the recipe kit's `memwatch.sh` with the GPU column read from amdgpu sysfs
  (`tools/memwatch-amd.sh`; the kit's script reads `nvidia-smi` only), from before the container started to after the run.
- `evidence/probe.json`: the recipe kit's `tools/probe.py` (ef9782c), taken after the run. The 3 GB of swap in use was already in use before the launch (`evidence/free-before.txt`).
- `evidence/free-before.txt`, `evidence/rocm-smi-before.txt`: the machine before the launch.
- `evidence/vision/`: the same set for the vision launch, plus `server-vram.csv` (llama-server's own VRAM per second),
  `vision-check.json` (the two image answers) and `peak.txt`.
- `tools/run-vision.sh`, `tools/procvram.sh`, `tools/vision/`: the vision run, the fdinfo probe, and the test images
  with their generator and checker.
