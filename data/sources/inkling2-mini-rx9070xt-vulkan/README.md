# Inkling 2 Mini on one RX 9070 XT 16 GB (llama.cpp Vulkan, GSQ-RCO IQ3_S + DSpark, vision, 128K)

Owner runs on Parth Thakre's machine, 2026-12-02 and 2026-12-03.

| | |
|---|---|
| Card | AMD Radeon RX 9070 XT 16 GB (gfx1201, Navi 48) |
| Host | Ryzen 7 9700X (with its iGPU), 32 GB DDR5, Fedora 45, kernel 7.3.6, podman |
| Engine | `ghcr.io/ggml-org/llama.cpp@sha256:ed4391b3…` (`server-vulkan`, b12921, `08dc1ce`), Mesa RADV 26.0.8 inside the image |
| Weights | `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF@f0da1097`: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (sha256 `8a351537…`), `dspark-Inkling-2-Mini-Q8_0.gguf` (`7cca0010…`) and `mmproj-Inkling-2-Mini-BF16.gguf` (`4f8608d0…`), checked against the Hub LFS hashes |
| Launch | `registry/launches/llama.cpp-vulkan-inkling-2-mini-gsq-rco-iq3-s-dspark-vision-128k-rx-9070-xt.json` |

The projector runs on the CPU (`--no-mmproj-offload`), so its 0.6 GB stays in system RAM and the card holds the model,
the drafter and the 128K q8_0 caches.

## Lab runs

Each run is `tools/run-vision.sh`: it starts the container from `lab.py`'s own rendering of the launch (same image digest,
arguments and shm, only the card's render node passed in), runs `lab.py try … --on endpoint`, then sends two test
images through the endpoint (`tools/vision/`). It samples llama-server's own VRAM from amdgpu fdinfo once a second
(`tools/procvram.sh`), so that figure does not move with whatever else is on the card. All six runs passed all six
gates and answered both images correctly (`4729`, a red circle and a blue square).

| run (UTC) | launch | decode | prefill | llama-server VRAM, gates / images | device peak (at start) | MemAvailable fall | 1920x1080 prompt |
|---|---|---|---|---|---|---|---|
| 20261202T190008 | earlier | 41.1 | 1,162 | 14,336 / 14,365 MiB | 15,378 (1,062) MiB | 2.4 GB | 5.3 s |
| 20261202T190252 | earlier | 41.8 | 1,067 | 14,346 / 14,407 MiB | 16,081 (1,076) MiB | 5.4 GB | 5.4 s |
| 20261202T190523 | earlier | 45.9 | 1,184 | 14,325 / 14,365 MiB | 16,029 (1,415) MiB | 2.7 GB | 7.8 s |
| 20261203T060745 | current | 46.5 | 1,260 | 14,325 / 14,366 MiB | 14,539 (57) MiB | 1.9 GB | 5.3 s |
| **20261203T060946** | **current** | **47.5** | **1,243** | **14,325 / 14,366 MiB** | **14,583 (57) MiB** | **2.1 GB** | **5.2 s** |
| 20261203T061144 | current | 48.7 | 1,257 | 14,325 / 14,365 MiB | 14,422 (57) MiB | 1.9 GB | 5.2 s |

- The recipe's proof is the median of the three runs of the current launch (bold). The other five are in
  `evidence/lab-runs/`, each with its `lab.py` run record.
- "Earlier" is the same arguments with older `setup` text and no `needs`; changing either changes `launch_sha256`, so
  the current launch was run again. The current `setup` quotes the earlier three runs' figures, and the current runs
  stay inside them.
- On 2026-12-02 the desktop ran on this card (1.0-1.4 GiB before the start). On 2026-12-03 it ran on the iGPU and the card
  started at 57 MiB. That is the difference in device peaks, and likely in decode as well.
- The context gate recalled `58213` from a 91,890-token prompt in every run. Decode is the lab's speed gate: one story
  prompt, where the drafter is accepted only about a fifth of the time.
- `needs.host_ram_gb` is 6: the largest MemAvailable fall in any run (5.4 GB), rounded up. `disk_gb` is the three files.
- The 640x360 image's prompt took 0.7-1.1 s and the 1920x1080 image's 5.2-7.8 s (llama-server's `prompt eval time`;
  the projector encodes on the CPU).

## Which GPU `Vulkan0` is

The registry matches this card as `amd-rocm`, so `app/core/local-ai` passes every AMD render node into the container (ROCm
needs them all), not only the card's. `evidence/device-order.txt` is `llama-server --list-devices` in the pinned image
with both of this machine's AMD render nodes passed, in both orders: the RX 9070 XT is `Vulkan0` and the 9700X iGPU
`Vulkan1` either way, because llama.cpp lists discrete GPUs before integrated ones. With a second discrete AMD card in
the machine, `Vulkan0` could be that card instead; the launch's `setup` says so.

## Files

- `evidence/lab-runs/<run>/`: `lab-try.log`, `run-record.json` (the current proof's record is in `data/lab-runs/`),
  `server.log`, `memwatch.csv` (the recipe kit's `memwatch.sh` with the GPU column read from amdgpu sysfs,
  `tools/memwatch-amd.sh`), `server-vram.csv` (llama-server's own VRAM per second), `vision-check.json`, `peak.txt`,
  and the machine before the start (`free-before.txt`, `rocm-smi-before.txt`). The proof run also has
  `rendered-launch.json` (`lab.py render` of the recipe), as does 20261202T190523 for the earlier launch.
- `evidence/probe.json`: the recipe kit's `tools/probe.py` (ef9782c), taken after the 2026-12-03 runs.
- `evidence/device-order.txt`: the Vulkan device order check above.
- `tools/run-vision.sh`, `tools/run-container.sh`, `tools/memwatch-amd.sh`, `tools/procvram.sh`, `tools/vision/`: the run,
  the container start, the samplers, and the test images with their generator and checker. `PCI` and `DEV` select the
  card on another machine (defaults: this machine's `pci-0000:03:00.0` and `card1`).
