# Inkling 2 Mini on one RX 9070 XT 16 GB (llama.cpp Vulkan, GSQ-RCO IQ3_S + DSpark, 128K)

Owner run on Parth Thakre's machine, 2026-12-02.

| | |
|---|---|
| Card | AMD Radeon RX 9070 XT 16 GB (gfx1201, Navi 48), also driving the desktop (~1 GiB) |
| Host | Ryzen 7 9700X, 32 GB DDR5, Fedora 45, kernel 7.3.6, podman |
| Engine | `ghcr.io/ggml-org/llama.cpp@sha256:ed4391b3…` (`server-vulkan`, b12921, `08dc1ce`), Mesa RADV 26.0.8 inside the image |
| Weights | `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF@f0da1097`: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (sha256 `8a351537…`) and `dspark-Inkling-2-Mini-Q8_0.gguf` (sha256 `7cca0010…`), both checked against the Hub LFS hashes |
| Launch | `registry/launches/llama.cpp-vulkan-inkling-2-mini-gsq-rco-iq3-s-dspark-128k-rx-9070-xt.json` |

## Lab result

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
- Vision with DSpark peaks at 15.73 GiB of 15.92 with the desktop running, too close to submit. A text-only launch
  was chosen because the drafter's +30% on code matters more to coding agents than images.

## Files

- `evidence/lab-try.log`, `evidence/server.log`: the lab run and the container's log for it.
- `evidence/rendered-launch.json`: `lab.py render` of the recipe.
- `evidence/memwatch.csv`: the recipe kit's `memwatch.sh` with the GPU column read from amdgpu sysfs
  (`tools/memwatch-amd.sh`; the kit's script reads `nvidia-smi` only), from before the container started to after the run.
- `evidence/probe.json`: the recipe kit's `tools/probe.py` (ef9782c), taken after the run. The 3 GB of swap in use was already in use before the launch (`evidence/free-before.txt`).
- `evidence/free-before.txt`, `evidence/rocm-smi-before.txt`: the machine before the launch.
