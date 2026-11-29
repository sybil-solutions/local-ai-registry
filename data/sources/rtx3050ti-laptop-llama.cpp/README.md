# RTX 3050 Ti Laptop (4 GB): LFM3-1.7B and LFM2.5-2.6B on llama.cpp

Two RTX A2000 Laptop launches were run on the owner's NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB, GA107, 40 W default power limit) in a Dell XPS 15 9510, with `lab.py try --on endpoint`. Both passed all six gates twice:

- **older lab:** 2026-11-25, `lab/lab.py` at 1c43bdeb (SHA256 67747d39…0cade);
- **current lab:** 2026-11-29, the unchanged lab of main at 7ab8b094 (SHA256 da0ef8df…6d5f), which has the new reasoning probe from 89f65222.

The current lab's `try --dry-run` rendered both launches byte-identical to the older lab's renders. The recipes carry both proofs, the current lab's first. The four run records are committed under `lab/runs/`, and the SHA256 of each, taken without the trailing newline, starts with its proof's `log` value.

| Recipe | Lab | Decode tok/s | Prefill tok/s | Recall | Peak GPU memory | Host RAM drop | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `lfm3-1.7b.llama.cpp.128k` | current | 100.5 | 2,198 | 58213 at 91,882 tokens | 2,501 MiB | 0.77 GB | sha256:b2f06279be7abb59 |
| | older | 100.7 | 2,252 | 58213 at 91,882 tokens | 2,500 MiB | 0.53 GB | sha256:48d61641a238a356 |
| `lfm2.5-2.6b.llama.cpp.64k` | current | 74.9 | 1,696 | 58213 at 45,462 tokens | 2,477 MiB | 0.70 GB | sha256:ad6d9fe77d4e807a |
| | older | 72.3 | 1,531 | 58213 at 45,462 tokens | 2,476 MiB | 0.36 GB | sha256:fa88093fb0309dd9 |

How the numbers were measured:

- **Decode and prefill** are the lab's own figures.
- **Peak GPU memory and host RAM drop** come from the recipe kit's `memwatch.sh`, sampled once a second: MemAvailable before the server started minus its lowest point.
- **No limits.** Every answer ended on its own. The lab sends no `max_tokens`, and neither launch sets `--n-predict` or a reasoning budget.

## The launches

Both launches are the RTX A2000 Laptop launches with only these changes, besides `id` and `about`:

- **LFM3-1.7B:** the context is 131,072 instead of 262,144, in `--ctx-size`, `ctx` and `plugin.serving`.
- **Both:** `needs.host_ram_gb` is 1 instead of 2. That is the largest MemAvailable drop measured before the first gated run, rounded up: LFM3 0.63 and 0.99 GB, LFM2.5-2.6B 0.47 GB. Every gated run afterwards stayed within it.

Everything else is unchanged:

- the image `ghcr.io/ggml-org/llama.cpp:server-cuda12@sha256:821d0ae4…b6c4c7` (llama.cpp b12124, read from the image's `--version`);
- the q8_0 KV cache and `--n-gpu-layers 999 --fit off`, so the whole model sits on the GPU;
- flash attention on;
- the sampling defaults.

The weights' SHA256 values match the Hub's LFS ids ([`preflight/weights-sha256.txt`](preflight/weights-sha256.txt)).

## Power and temperature

The GPU's enforced power limit stayed at 40 W in every row of all four runs' `clocks.csv` (logged every 5 s). While the GPU was busy, its memory clock stayed at 5,501 MHz.

The core clock was thermally limited: the throttle reason was SW thermal slowdown, the median SM clock was 937 MHz against a maximum of 2,100, and the GPU ran at 60–89 °C. That is this laptop's stock behaviour, and nothing was changed. The power and clock settings were recorded once in [`preflight/nvidia-smi-power-clock.txt`](preflight/nvidia-smi-power-clock.txt).

This laptop's firmware lowers the GPU limit to 20 W under sustained combined CPU and GPU load. It did that during runs of launches that offload to the CPU, but never during these two launches, which run entirely on the GPU. Before each current-lab run, a script waited until the CPU package was below 60 °C and the limit read 40 W twice, a minute apart; the older-lab runs had no such wait.

## Machine

- **Hardware.** Dell XPS 15 9510, BIOS 1.31.0, AC power, power profile `balanced`. Intel i7-11800H, 31 GiB RAM.
- **GPU.** Driver 615.78.08, CUDA UMD 13.4 ([`preflight/probe.json`](preflight/probe.json), kit `tools/probe.py`).
- **Software.** Rootful Docker 29.9.2 with the NVIDIA Container Toolkit. The port was published on 127.0.0.1 only, and the weights were mounted read-only from the local NVMe.
- **GPU free before each run.** The display ran on the Intel iGPU, and no process held the NVIDIA GPU before each run.

## Files

- **`evidence/<recipe>-<run timestamp>/`**, one directory per proof:
  - `docker-run.txt`, the exact command, started from the lab's dry-run rendering, with the host's weights directory replaced by `<models-dir>`;
  - `server.log`, saved before the container was removed;
  - `memwatch.csv` (1 s) and `clocks.csv` (5 s).
- **`preflight/`**: the kit probe (its storage `path` and `device` replaced by placeholders), `nvidia-smi -q -d POWER,CLOCK`, and the weight hashes.

## Not included

These were tried on the same machine and did not qualify. We excluded their logs from the repo because they add lots of noise and contribute little.

- **LFM2.5-8B-A1B Q4_0 at 64k**, with llama.cpp's default fit and part of the model in host RAM. It passed 6/6 with the older lab. With the current lab it answered the context recall wrong (`142`) after 13,476 reasoning tokens.
- **Qwen3.6-35B-A3B Q4_0 + MTP at 128k and 64k.** It failed the speed gate at 9.1–9.2 tok/s once the firmware cut the GPU to 20 W.

Neither launch is in the registry.
