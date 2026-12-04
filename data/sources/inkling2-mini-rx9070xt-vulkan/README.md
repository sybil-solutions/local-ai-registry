# Inkling 2 Mini on one RX 9070 XT 16 GB (llama.cpp Vulkan, GSQ-RCO IQ3_S + DSpark, vision, 128K)

Owner runs on Parth Thakre's machine, 2026-12-02 and 2026-12-03.

| | |
|---|---|
| Card | AMD Radeon RX 9070 XT 16 GB (gfx1201, Navi 48) |
| Host | Ryzen 7 9700X (with its iGPU), 32 GB DDR5, Fedora 45, kernel 7.3.6, podman |
| Engine | `ghcr.io/ggml-org/llama.cpp@sha256:ed4391b3…` (`server-vulkan`, b12921, `08dc1ce`), Mesa RADV 26.0.8 inside the image |
| Weights | `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF@f0da1097`: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, `dspark-Inkling-2-Mini-Q8_0.gguf` and `mmproj-Inkling-2-Mini-BF16.gguf`. Sizes and full sha256 of the files served, next to the Hub's LFS oids (all match): `evidence/weights-sha256.txt` |
| Launch | `registry/launches/llama.cpp-vulkan-inkling-2-mini-gsq-rco-iq3-s-dspark-vision-128k-rx-9070-xt.json` |

The projector runs on the CPU (`--no-mmproj-offload`), so its 0.6 GB stays in system RAM and the card holds the model,
the drafter and the 128K q8_0 caches.

## Lab runs

Each run is `tools/run-vision.sh`. It starts the container from `lab.py`'s own rendering of the launch (same image
digest, arguments and shm), runs `lab.py try … --on endpoint`, then sends two test images through the endpoint
(`tools/vision/`). It samples llama-server's own VRAM from amdgpu fdinfo once a second (`tools/procvram.sh`), so that
figure does not move with whatever else is on the card. Since the E runs, `tools/run-container.sh` also passes the
launch's env and the devices the app passes for this card (`/dev/kfd` and every AMD render node); the A to D runs passed
only the card's render node and no env. All twelve runs passed all six gates, recalled `58213` from a 91,890-token
prompt and answered both images correctly (`4729`, a red circle and a blue square).

| run (UTC) | launch | decode | prefill (lab / server) | context answer | llama-server VRAM, gates / images | card peak (at start) | MemAvailable fall | 1920x1080 prompt |
|---|---|---|---|---|---|---|---|---|
| 20261202T190008 | A | 41.1 | 1,162 / 1,237 | 248 tok | 14,336 / 14,365 MiB | 15,378 (1,062) MiB | 2.4 GB | 5.3 s |
| 20261202T190252 | B | 41.8 | 1,067 / 1,131 | 253 tok | 14,346 / 14,407 MiB | 16,081 (1,076) MiB | 5.5 GB | 5.4 s |
| 20261202T190523 | C | 45.9 | 1,184 / 1,254 | 244 tok | 14,325 / 14,365 MiB | 16,029 (1,415) MiB | 2.8 GB | 7.8 s |
| 20261203T060745 | D | 46.5 | 1,260 / 1,298 | 133 tok | 14,325 / 14,366 MiB | 14,539 (57) MiB | 1.9 GB | 5.3 s |
| 20261203T060946 | D | 47.5 | 1,243 / 1,295 | 172 tok | 14,325 / 14,366 MiB | 14,583 (57) MiB | 2.2 GB | 5.2 s |
| 20261203T061144 | D | 48.7 | 1,257 / 1,293 | 132 tok | 14,325 / 14,365 MiB | 14,422 (57) MiB | 1.9 GB | 5.2 s |
| 20261203T063244 | E | 46.6 | 1,271 / 1,302 | 115 tok | 14,325 / 14,365 MiB | 14,422 (57) MiB | 2.7 GB | 5.1 s |
| 20261203T063451 | E | 47.6 | 1,237 / 1,295 | 205 tok | 14,325 / 14,365 MiB | 14,422 (57) MiB | 2.1 GB | 5.4 s |
| 20261203T063724 | E | 47.7 | 885 / 1,293 | 2,207 tok | 14,325 / 14,365 MiB | 14,422 (57) MiB | 2.3 GB | 5.1 s |
| **20261203T070151** | **F** | **49.1** | **1,243 / 1,296** | **197 tok** | **14,325 / 14,365 MiB** | **14,474 (57) MiB** | **2.5 GB** | **5.5 s** |
| 20261203T070410 | F | 46.1 | 1,232 / 1,295 | 231 tok | 14,325 / 14,365 MiB | 14,422 (57) MiB | 2.4 GB | 5.1 s |
| 20261203T070622 | F | 52.3 | 1,240 / 1,295 | 185 tok | 14,325 / 14,365 MiB | 14,423 (57) MiB | 2.5 GB | 5.1 s |

- **F** is the launch in this PR. The recipe's proof is the median of its three runs by decode (bold). Every run has its
  `lab.py` run record: the proof's is in `data/lab-runs/`, the others in `evidence/lab-runs/<run>/run-record.json`.
- A to F have the same image, arguments and weights. They differ in the hashed `setup` text, in D's `needs`, and in E's
  `env` (`MESA_VK_DEVICE_SELECT`, below). Each change gave a new `launch_sha256`, so the launch was run again. C, D, E and
  F have a saved `rendered-launch.json`; A's and B's renders weren't kept, so for those two "same arguments" rests on the
  owner's word. A to C supply the upper ends of the VRAM ranges quoted in `setup`.
- Prefill (lab) is `lab.py`'s figure for the whole context request: prompt tokens over the time until the answer is
  complete. Server is llama-server's own `prompt eval time` for the same 91,890 tokens. In 20261203T063724 the model
  wrote a 2,207-token answer (32.7 s of decoding) where the others wrote 115-253 tokens, hence 885 against 1,293.
- On 2026-12-02 the desktop ran on this card (1.0-1.4 GiB before the start). On 2026-12-03 it ran on the iGPU and the card
  started at 57 MiB. That accounts for the difference in card peaks, and probably for the difference in decode.
- llama-server's VRAM is sampled once a second. The card's own counter is higher by up to about 300 MiB at single
  samples (14,583 MiB in 20261203T060946), so `setup` leaves about 1.7 GB for anything else on the card, not 1.9.
- Decode is the lab's speed gate: one story prompt, where the drafter is accepted only about a fifth of the time.
- MemAvailable fall is the first sample (before the container starts) minus the lowest. `memwatch.csv` keeps the
  recipe kit's units, `/proc/meminfo`'s kB divided by 10^6; the table and `setup` convert to decimal GB (x1.024).
  `needs.host_ram_gb` is 6, the largest fall (5.5 GB) rounded up. `disk_gb` is the three files.
- The 640x360 image's prompt took 0.7-1.1 s and the 1920x1080 image's 5.1-7.8 s (llama-server's `prompt eval time`;
  the projector encodes on the CPU).

## Which GPU `Vulkan0` is

The registry matches this card as `amd-rocm`, so `app/core/local-ai` passes the GPUs of the KFD topology into the
container (ROCm needs them all), not only the card's render node. llama.cpp keeps the Vulkan device order, and that
order comes from the Vulkan loader and Mesa's device-select layer: with both of them told not to sort, the 9700X iGPU is
`Vulkan0` (`evidence/device-order.txt`). With their defaults the card came first on this machine, also when its
`boot_vga` files were swapped to simulate firmware that boots on the iGPU. A reviewer's run found the iGPU first in
that case; it did not reproduce here. Either way, the launch sets `MESA_VK_DEVICE_SELECT=1002:7550!`, which leaves only
devices with that PCI ID visible. The same file shows that with and without the simulated iGPU boot; E and F used it.
The RX 9070, RX 9070 XT and RX 9070 GRE all have PCI ID 1002:7550, so the machine should have exactly one of them;
with two, which one Mesa keeps wasn't tested.

## Files

- `evidence/lab-runs/<run>/`: `lab-try.log`, `run-record.json`, `server.log`, `memwatch.csv` (the recipe kit's
  `memwatch.sh` with the GPU column read from amdgpu sysfs, `tools/memwatch-amd.sh`), `server-vram.csv` (llama-server's
  own VRAM per second), `vision-check.json`, `peak.txt`, and the machine before the start (`free-before.txt`,
  `rocm-smi-before.txt`). 20261202T190523, 20261203T060946, 20261203T063451 and the proof run also have
  `rendered-launch.json` (`lab.py render`).
- `evidence/weights-sha256.txt`, `evidence/device-order.txt`: the checks above.
- `evidence/probe.json`: the recipe kit's `tools/probe.py` (ef9782c), taken after the 2026-12-03 E runs.
- `tools/run-vision.sh`, `tools/run-container.sh`, `tools/memwatch-amd.sh`, `tools/procvram.sh`, `tools/vision/`: the run,
  the container start, the samplers, and the test images with their generator and checker. `DEV` selects the card's
  sysfs directory on another machine (default `card1`). The scripts and checker were hardened during review; the
  current checker passes all 24 recorded image answers.
