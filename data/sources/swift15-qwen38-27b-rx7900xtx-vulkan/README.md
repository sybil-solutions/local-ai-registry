# Swift-1.5-Qwen3.8-27B on one RX 7900 XTX 24 GB (llama.cpp Vulkan, GSQ-RCO IQ3_S + MTP, 128K and 256K)

Owner run on Eduard-Lukas's machine, 2026-12-02 and 2026-12-03.

| | |
|---|---|
| Card | AMD Radeon RX 7900 XTX 24 GB (Navi 31, gfx1100, 24,560 MiB); the display runs on the Ryzen's iGPU, so the card is otherwise idle |
| Host | Omarchy 4.5.0, kernel 7.2.15-4-omarchy, Ryzen 9 7900X (24 threads), 32 GB RAM, NVMe (XG7000-1TB), docker 29.9.2 |
| Engine | `ghcr.io/ggml-org/llama.cpp@sha256:1086b881…` (llama.cpp b11176, commit `f805c57a2`), Mesa RADV 26.2.5 inside the image, Vulkan backend |
| Weights | `ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF@d74895bb`: `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (12.12 GB, sha256 `9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5`), checked against the Hub's `SHA256SUMS` |
| Launches | 128K: `registry/launches/llama.cpp-vulkan-swift-1.5-qwen3.8-27b-iq3-s-mtp-128k-rx-7900-xtx.json`; 256K: `…-256k-rx-7900-xtx.json` |

The same image, the same weights and the same MTP window as the accepted `rx-9070-xt-16gb` and
`rx-7800-xt-16gb` launches for this model, ported to the 24 GB card, with the three things the
bigger card allows or needs: `-t 8` (this host has 24 threads), `--device Vulkan0` (so the
model cannot land on the iGPU) and, at 128K, an **8-bit KV cache** — see the tuning table for
why the 16 GB cards cannot use one and this one should.
**Swift-1.5-Qwen3.8-27B had no recipe on the RX 7900 XTX before this one**, and it is the first
single-card recipe the registry's Docker-only plugin can offer on that card: the only recipe
the plugin had there was a two-card vLLM setup, which a one-card owner cannot run.

## Lab result: 131,072 tokens

`lab.py try … --on endpoint` against the container started by `tools/run-docker.sh`, which
takes the image, the entrypoint, the arguments and the shm from `lab.py`'s own rendering and
passes only the card's render node and its `/dev/kfd`. All six gates passed
(`evidence/lab-try.log`; record
`data/lab-runs/rx-7900-xtx-24gb.swift-1.5-qwen3.8-27b.…128k.20261203T083111.json`).

| | |
|---|---|
| decode (speed gate) | **88.6 tok/s**, 2,661 tokens in the 30 s window, counted with the server's own tokenizer |
| context gate | `58213` recalled from a **106,294-token** prompt, 223.5 s |
| prefill | 476 tok/s over the whole request (the server's own rate while the prompt filled: 483 tok/s at 106,248 tokens) |
| MTP draft | 95.1 % acceptance over the long answer (6,677 accepted of 7,018), mean draft length 3.60 of 3 |
| device memory | **17,894 MiB** card peak of 24,560, with the desktop holding 648 MiB before the launch; the server itself holds 16,730 MiB at rest |
| host RAM | MemAvailable never fell below 19.76 GB; the weights are mmapped, so the server costs ~2.8 GB |
| swap | 1.27 GB in use before the launch and 1.27 GB at peak: it did not grow |
| model load | 4.5 s from container start to `model loaded`, with the weights in the page cache |

## Lab result: 262,144 tokens

The same image and weights at a 262,144-token window: only `--ctx-size` raised, and the KV
cache kept at 5/4 bits because the 8-bit one does not fit at this window. All six gates passed
again (`evidence/256k/lab-try.log`; record
`data/lab-runs/rx-7900-xtx-24gb.swift-1.5-qwen3.8-27b.…256k.20261203T081014.json`).

| | 128K (q8_0 KV) | 256K (q5_0/q4_1 KV) |
|---|---|---|
| decode (speed gate) | **88.6 tok/s** | **72.7 tok/s** (2,182 tokens in the 30 s window) |
| decode, server's own rate | — | 92.1 tok/s over the whole 25,294-token answer |
| context gate | `58213` from 106,294 tokens | **`58213` from 213,612 tokens**, 891.6 s |
| prefill over the whole request | 476 tok/s | 240 tok/s, attention-bound as the window deepens: 574 tok/s at 53k → 444 tok/s at 90k → 253 tok/s at 200k → 241 tok/s at 213k |
| MTP draft acceptance | 95.1 % | 96.6 % (18,132 of 18,770), mean length 3.72 of 3 |
| device memory | 16,730 MiB server / 17,894 card | 18,154 MiB server / 18,911 card of 24,560 |
| host RAM, lowest MemAvailable | 19.76 GB | 17.79 GB |
| swap | 1.27 GB, no growth | 1.33 GB, no growth |

**Why the 256K speed gate reads lower than the server's own rate:** the gate is the first
30 s of a streamed answer measured *right after* the 213k-token context gate, so it pays for
the KV and draft caches that the long prompt left behind; the same answer then settles at
92.1 tok/s. The gate number is the conservative one and is what the recipe records.

The card has 5.5 GiB of VRAM free at 256K (card peak, desktop included) and 6.5 GiB at 128K.
Growing the window further needs a smaller KV cache; that was not measured, and the numbers
above are what the two launches actually hold.

## The kit's protocol (`tools/sweep.py`)

The recipe kit's `tools/sweep.py` measures prefill at 8k/16k/32k/64k with unique prompts and
decode at 1–4 concurrent users, two rounds each. It talks SGLang's native `/generate`, so
the copy used here posts to llama.cpp's `/completion` instead (the protocol, the lengths, the
concurrency levels and the aggregation are unchanged); the run is on the shipped 128K launch,
in `evidence/sweep.json`.

| prefill | 8,192 | 16,384 | 32,768 | 65,536 |
|---|---|---|---|---|
| tok/s | 829.4 | 798.9 | 716.9 | 587.8 |

| decode | C1 | C2 | C3 | C4 | C1 @ 32k |
|---|---|---|---|---|---|
| aggregate tok/s | 71.72 | 74.96 | 74.85 | 73.49 | 63.92 |
| per stream tok/s | 71.69 | 75.56 | 75.69 | 74.39 | — |

Two to four users are slightly *faster* in total than one: at one stream the card is not
saturated, so a second stream fills the gaps.

Three harnesses, three numbers, and they are not comparable: the sweep counts from the first
token to the last of a greedy answer with a cache-bust nonce (71.72 tok/s at C1), the lab's
speed gate counts the client tokens of the first 30 s of a streamed answer at temperature 0.8
(88.6 tok/s), and the server's own rate over a whole answer at 256K is 92.1 tok/s.

## Why these settings

The launch is the accepted RX 9070 XT configuration, plus `-t 8`, `--device Vulkan0` and the
8-bit KV cache at 128K. The batch sizes and the MTP window come from the sibling runs.

| card | KV | context | decode | prefill | source |
|---|---|---|---|---|---|
| RX 7800 XT 16 GB | q5_0/q4_1 | 131,072 | 46.1 / 49.6 tok/s | 229 / 230 tok/s | `data/lab-runs/rx-7800-xt-16gb.swift-1.5-qwen3.8-27b.…` |
| RX 9070 XT 16 GB | q5_0/q4_1 | 131,072 | 54.0 tok/s | 432 tok/s | `data/lab-runs/rx-9070-xt-16gb.swift-1.5-qwen3.8-27b.…` |
| **RX 7900 XTX 24 GB** | **q8_0/q8_0** | **131,072** | **88.6 tok/s** | **476 tok/s** | this run |
| **RX 7900 XTX 24 GB** | **q5_0/q4_1** | **262,144** | **72.7 tok/s** | **240 tok/s** | this run |

The XTX's 960 GB/s against the 9070 XT's 645 GB/s is most of the difference; the rest is the
8-bit cache.

## The tuning table

The acceptance gates sample at the model's default temperature, so every answer has a
different length and the rate moves with it. `tools/ab.py` removes that confound: temperature
0, 512 tokens, the same two prompts, three server starts per configuration and three samples
per prompt per start. Full data in `evidence/tuning/`.

| configuration | decode, story | decode, code | server VRAM |
|---|---|---|---|
| q5_0/q4_1 KV (what the 16 GB cards use) | 58.6 tok/s (starts: 58.1 / 58.6 / 58.9) | 75.3 tok/s (74.6 / 75.5 / 75.4) | 15,056 MiB |
| **q8_0/q8_0 KV (shipped at 128K)** | **61.1 tok/s** (61.1 / 61.2 / 60.9) | **78.0 tok/s** (78.0 / 78.0 / 77.5) | 16,730 MiB |

The per-start medians are listed because they settle the question: across three independent
server starts the two configurations **do not overlap**. The 8-bit cache is **+4.2 % on the
story and +3.4 % on the code prompt** — a real, reproducible gain at +1,674 MiB of VRAM — and
it is also *higher precision* than the 5/4-bit cache the 16 GB cards need to fit the same
window. That is why the 128K launch here ships it and the siblings do not: 17.9 GB of a 24.5 GB
card is affordable, 17.9 GB of a 16 GB card is not.

At 256K the 8-bit cache would no longer fit (the KV cache roughly doubles with the window), so
that launch keeps 5/4 bits. The 256K recipe's gate numbers above are on 5/4 bits.

Inside a start, one sample is an outlier: the first long generation of a fresh server is slower
(64.4 tok/s against 75–77 on the code prompt) because it pays for graph capture and cache
growth. `tools/ab.py` sends a full-length warm-up request that is not recorded, and the
per-start medians above are taken over the three recorded samples.

## The container

The image is taken by its pinned digest,
`ghcr.io/ggml-org/llama.cpp@sha256:1086b8815273e566bc0f549bac1d6d2dc469e6409a952cca3f502e53d72877e7`
(llama.cpp b11176, commit `f805c57a2`, Mesa RADV inside the image).

One note on how it got onto the machine: `docker pull` cannot finish here, because the CDN
cuts every response at 200 MiB and the 223 MiB layer restarts forever. The image was
therefore pulled with range requests, verified layer by layer against the registry's
digests, and handed to Docker as an OCI archive (`docker load`). The bytes are the ones the
digest names, and `docker run` takes the image by the pinned digest.

`tools/run-container.sh` is the same run without a container runtime: it executes the
image's own rootfs through bubblewrap, for a machine whose Docker daemon cannot be used.
The measured runs above used Docker.

## Files

- `evidence/lab-try.log`, `evidence/lab-run.json`: the 128K run, gate by gate, and its record.
- `evidence/server.log`: the container's own log, from `docker logs`, with the prompt and
  decode timings and the MTP acceptance.
- `evidence/memwatch.csv`: host RAM, swap and the card's VRAM once per second, from before the
  launch until after the gates (`tools/memwatch-amd.sh`; the kit's `memwatch.sh` reads
  `nvidia-smi` only, so it has no GPU column on AMD).
- `evidence/probe.json`: the recipe kit's `tools/probe.py`, taken after the run.
- `evidence/free-before.txt`, `evidence/rocm-smi-before.txt`, `evidence/meminfo-before.txt`:
  the machine before the launch.
- `evidence/sweep.json`: the kit's protocol run on the shipped 128K launch (prefill 8k–64k,
  decode C1–C4, C1 @ 32k).
- `evidence/tuning/`: `ab-base.json` and `ab-kv-q8.json` (the controlled A/B, with every
  sample and every start), `vram.txt` (the server memory of each configuration) and
  `launches/` (the launch each row used).
- `evidence/256k/`: the same set for the 262,144-token launch, plus its own `lab-run.json`.
- `tools/run-docker.sh`: the measured run (Docker), taking image, entrypoint, arguments and
  shm from the launch file.
- `tools/run-container.sh`: the same run through bubblewrap, for a machine whose Docker daemon
  cannot be used.
- `tools/run-lab.sh`: machine state, memory watch, server, the six gates, in that order.
- `tools/ab.py`: the controlled decode A/B behind the tuning table.
- `tools/bench.py`, `tools/bench-matrix.sh`, `tools/vram-matrix.sh`: the earlier exploratory
  harness (temperature 1.0), kept for reference; its logs are scratch and not published.
- `tools/memwatch-amd.sh`: the memory watch.
