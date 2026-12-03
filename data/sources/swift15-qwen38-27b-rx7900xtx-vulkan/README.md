# Swift-1.5-Qwen3.8-27B on one RX 7900 XTX 24 GB (llama.cpp Vulkan, GSQ-RCO IQ3_S + MTP, 128K)

Owner run on Eduard-Lukas's machine, 2026-12-02 (night of 2026-12-02/03).

| | |
|---|---|
| Card | AMD Radeon RX 7900 XTX 24 GB (Navi 31, gfx1100, 24,560 MiB), the display on the Ryzen's iGPU after this run, so the card was otherwise idle |
| Host | Omarchy, kernel 7.2.15-4-omarchy, Ryzen 9 7900X (24 threads), 30 GiB RAM, NVMe (XG7000-1TB), docker 29.9.2 |
| Engine | `ghcr.io/ggml-org/llama.cpp@sha256:1086b881…` (llama.cpp b11176, commit `f805c57a2`), Mesa RADV inside the image, Vulkan backend |
| Weights | `ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF@d74895bb`: `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (12.12 GB, sha256 `9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5`), checked against the Hub's `SHA256SUMS` |
| Launch | `registry/launches/llama.cpp-vulkan-swift-1.5-qwen3.8-27b-iq3-s-mtp-128k-rx-7900-xtx.json` |

This is the same image, the same arguments and the same weights as the accepted
`rx-9070-xt-16gb` and `rx-7800-xt-16gb` launches for this model, ported to the 24 GB card.
**Swift-1.5-Qwen3.8-27B had no recipe on the RX 7900 XTX before this one**, and it is the
first Vulkan/Docker recipe the registry can offer on that card, so the plugin sees it.

## Lab result

`lab.py try … --on endpoint` against the container started by `tools/run-docker.sh`, which
takes the image, the entrypoint, the arguments and the shm from `lab.py`'s own rendering and
passes only the card's render node and its `/dev/kfd`. All six gates passed
(`evidence/lab-try.log`; record
`data/lab-runs/rx-7900-xtx-24gb.swift-1.5-qwen3.8-27b.…128k.20261202T231708.json`).

| | |
|---|---|
| decode (speed gate) | **85.8 tok/s**, 2,574 tokens in the 30 s window, counted with the server's own tokenizer |
| decode, whole answer | 90.5 tok/s over 9,716 tokens (11.05 ms per token), the server's own number |
| context gate | `58213` recalled from a **106,294-token** prompt, 268.9 s |
| prefill | 395 tok/s over the whole request (the server's own average while the prompt filled: 401 tok/s at 105,736 tokens) |
| MTP draft | 93.7 % acceptance over the long answer (6,568 accepted of 7,007), mean draft length 3.51 of 3 |
| device memory | **15,813 MiB** peak of 24,560 (the desktop held 643 MiB before the server started) |
| host RAM | MemAvailable never fell below 20.25 GB of 23.0 GB; the weights are mmapped, so the server costs ~2.8 GB of RAM |
| swap | 0.23 GB, all of it after the launch (the host had none in use before) |
| model load | 4.5 s from container start to `model loaded`, with the weights in the page cache |

For the same model and the same launch, the RX 9070 XT reads 54.0 tok/s and the RX 7800 XT
46.1–49.6 tok/s. The XTX's 960 GB/s against the 9070 XT's 645 GB/s is what the difference is.

## Why these settings

The launch is the accepted RX 9070 XT configuration, unchanged except for `-t 8` (the host has
24 threads; the sibling runs used 4). Nothing was tuned on this card: the KV types, the batch
sizes and the MTP window come from the sibling runs, and the measurements below are the
first on the XTX.

| card | KV | context | decode | prefill | source |
|---|---|---|---|---|---|
| RX 7800 XT 16 GB | q5_0/q4_1 | 131,072 | 46.1 / 49.6 tok/s | 229 / 230 tok/s | `data/lab-runs/rx-7800-xt-16gb.swift-1.5-qwen3.8-27b.…` |
| RX 9070 XT 16 GB | q5_0/q4_1 | 131,072 | 54.0 tok/s | 432 tok/s | `data/lab-runs/rx-9070-xt-16gb.swift-1.5-qwen3.8-27b.…` |
| **RX 7900 XTX 24 GB** | **q5_0/q4_1** | **131,072** | **85.8 tok/s** | **395 tok/s** | this run |

The card has 8.7 GiB of VRAM left at 128K, so a longer window fits in the same launch's KV
types; the 192K variant is a separate launch and a separate run.

## The kit's protocol (`tools/sweep.py`)

The recipe kit's `tools/sweep.py` measures prefill at 8k/16k/32k/64k with unique prompts and
decode at 1–4 concurrent users, two rounds each. It talks SGLang's native `/generate`, so
the copy used here posts to llama.cpp's `/completion` instead (the protocol, the lengths, the
concurrency levels and the aggregation are unchanged); the run is in `evidence/sweep.json`.

| prefill | 8,192 | 16,384 | 32,768 | 65,536 |
|---|---|---|---|---|
| tok/s | 815.7 | 761.9 | 662.3 | 516.6 |

| decode | C1 | C2 | C3 | C4 | C1 @ 32k |
|---|---|---|---|---|---|
| aggregate tok/s | 71.95 | 74.89 | 74.33 | 74.22 | 61.58 |
| per stream tok/s | 71.91 | 75.62 | 75.18 | 75.03 | — |

Two to four users are slightly *faster* in total than one: at one stream the card is not
saturated, so a second stream fills the gaps.

Two harnesses, two numbers, and they are not comparable: the kit's sweep counts from the
first token to the last of a greedy answer with a cache-bust nonce (71.95 tok/s at C1), the
lab's speed gate counts the client tokens of the first 30 s of a streamed answer at
temperature 0.8 (85.8 tok/s). The server's own number over the whole answer is 90.5 tok/s.

## The tuning table

One setting changed at a time, each row its own launch file (llama.cpp takes the *first*
occurrence of a flag, so a changed setting cannot be appended to the published launch). The
decode is the server's own rate over a whole answer; the model samples at its default
temperature, so the answers differ in length between rows and the rate carries the run-to-run
noise: the shipped configuration measured 86.5 tok/s and 82.1 tok/s on two runs of the same
story prompt, about ±5 %.

| configuration | decode, story | decode, code | device memory (server) |
|---|---|---|---|
| **shipped: q5_0/q4_1 KV, -b 2048 -ub 512, MTP n=3, -t 8** | **82.1** | **81.0** | **15,076 MiB** |
| KV q8_0/q8_0 | 93.7 | 82.0 | 16,730 MiB |
| -ub 1024 | 94.3 | 80.9 | — |
| -t 16 | 91.9 | 84.4 | — |
| MTP draft n=2 | 94.7 | 82.1 | — |

Every variant lands inside the noise of the shipped configuration, and the one that costs
memory buys nothing measurable: an 8-bit KV cache is +1.65 GB of VRAM for a decode rate that
is within the ±5 % spread. The published launch therefore keeps the sibling cards'
configuration, and the 256K variant below uses the same KV types — at 262,144 tokens an 8-bit
cache would no longer fit.

## Lab result: 262,144 tokens

The same image and weights at a 262,144-token window
(`registry/launches/llama.cpp-vulkan-swift-1.5-qwen3.8-27b-iq3-s-mtp-256k-rx-7900-xtx.json`).
All six gates passed again (`evidence/256k/lab-try.log`; record
`data/lab-runs/rx-7900-xtx-24gb.swift-1.5-qwen3.8-27b.…256k.20261203T013109.json`).

| | 128K | 256K |
|---|---|---|
| decode (speed gate) | 85.8 tok/s | **87.1 tok/s** (2,616 tokens in the 30 s window) |
| context gate | `58213` from a 106,294-token prompt | **`58213` from a 213,612-token prompt**, 890.8 s |
| prefill over the whole request | 395 tok/s | 240 tok/s (attention-bound as the window deepens: 691 tok/s at 30k, 275 tok/s at 180k) |
| device memory (server) | 15,076 MiB | 18,816 MiB of 24,560 |
| host RAM | MemAvailable ≥ 20.25 GB | MemAvailable ≥ 18.38 GB |

The card has 5.7 GiB of VRAM left at 256K, so the window cannot grow much further with this
quantization; a q4_0 KV cache would buy another ~48K tokens at the cost of the cache's
accuracy.

## The container

The image was pulled from `ghcr.io` with range requests and verified layer by layer against
the registry's digests, then handed to Docker as an OCI archive (`docker load`). A plain
`docker pull` cannot finish it here: the CDN cuts every response at 200 MiB, so the 223 MiB
layer restarts forever. The bytes are the same ones the digest names, and `docker run` takes
the image by its pinned digest:

```
ghcr.io/ggml-org/llama.cpp@sha256:1086b8815273e566bc0f549bac1d6d2dc469e6409a952cca3f502e53d72877e7
```

`tools/run-container.sh` is the same run without a container runtime: it executes the
image's own rootfs through bubblewrap. It is the fallback for a machine whose Docker daemon
cannot be used; the measured run above used Docker.

## Files

- `evidence/lab-try.log`: the lab run, gate by gate.
- `evidence/lab-run.json`: the run record the lab wrote.
- `evidence/server.log`: the container's own log, from `docker logs`, including the prompt
  and decode timings and the MTP acceptance.
- `evidence/memwatch.csv`: host RAM, swap and the device's VRAM once per second, from before
  the launch until after the gates (`tools/memwatch-amd.sh`; the recipe kit's `memwatch.sh`
  reads `nvidia-smi` only, so it has no GPU column on AMD).
- `evidence/probe.json`: the recipe kit's `tools/probe.py`, taken after the run.
- `evidence/free-before.txt`, `evidence/rocm-smi-before.txt`, `evidence/meminfo-before.txt`:
  the machine before the launch.
- `evidence/sweep.json`: the kit's protocol run (prefill 8k–64k, decode C1–C4, C1 @ 32k).
- `evidence/tuning/`: the tuning table — the decode of every configuration
  (`decode.txt`), the launch each of them used (`launches/`), the container logs
  (`server-*.log`) and the device memory each one holds (`vram.txt`).
- `evidence/256k/`: the same set for the 262,144-token launch.
- `tools/run-docker.sh`: the measured run (Docker), taking image, entrypoint, arguments and
  shm from the launch file.
- `tools/run-container.sh`: the same run through bubblewrap, for a machine without a
  usable container runtime.
- `tools/run-lab.sh`: machine state, memory watch, server, the six gates, in that order.
- `tools/bench.py`: replay of the lab's context prompt and a streamed decode, for A/B runs
  of one setting against another.
- `tools/bench-matrix.sh`, `tools/vram-matrix.sh`: the tuning table and the device memory
  of every configuration.
- `tools/memwatch-amd.sh`: the memory watch.
