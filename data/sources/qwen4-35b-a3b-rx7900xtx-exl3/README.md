# Qwen4-35B-A3B on one RX 7900 XTX 24 GB (ExLlamaV3 + TabbyAPI, EXL3 3.65 bpw + MTP, vision, 128K / 256K)

Owner runs, 2026-12-05. These are the recipe-kit protocol measurements for bounty #219 on a card that can't be rented,
so they include `probe.py` output and a memwatch log.

| | |
|---|---|
| Card | AMD Radeon RX 7900 XTX 24 GB (gfx1100, Navi 31). The desktop also ran on it, using about 0.57 GB |
| Host | Ryzen 7 7800X3D, 32 GB DDR5, Arch-based distro, kernel 7.3.6, Kingston NVMe (`evidence/probe.json`) |
| Engine | ExLlamaV3 v1.7.0 `56e52987512477e61531ea52b9faaf2b885b0f8f`, built from source with `PYTORCH_ROCM_ARCH=gfx1100`; TabbyAPI `5a9afb1620734c22aeb46af86cdd6642ea7fa970`; torch 2.13.0+rocm10.0.0 wheels |
| Weights | `turboderp/Qwen4-35B-A3B-exl3@4e07bf6` (`3.65bpw_h5_ng8`). All 25 files are hashed in `evidence/weights-sha256.txt`; the 20.8 GB `ngram_embedding.safetensors` matches the Hub's LFS sha256 |
| Launches | `registry/launches/exllamav3-rocm-qwen4-35b-a3b-exl3-3.65bpw-mtp2-vision-128k-rx-7900-xtx-24gb.json` (8-bit KV) and `…-mtp2-kv4-vision-256k-…` (4-bit KV) |

Profile: the model's built-in MTP head drafts 2 tokens, prefill chunks are 4,096, the vision tower is on the GPU, and
`max_batch_size` is 1. `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` is required: without it, long prefills
fragment the HIP allocator, and the whole card peaked at 23.9 GB (128K) and 24.3 GB (256K). With it the peaks were
21.6 and 22.2 GB, with the same speed. ExLlamaV3 streams the n-gram table from disk, so the launches declare
`fast_storage: nvme`.

## Install

Everything ran on one clean install made with `tools/install.sh`, which follows the launch's setup text. Each server
used the launch's own `config.text` and `env`.

## Kit protocol (tools/kitrun2.sh)

The kit's `tools/sweep.py` (kit `ef9782c`) speaks SGLang's native API (`/server_info`, `/generate` with `input_ids`).
Against TabbyAPI it returns 404. `tools/sweep_openai.py` is a port that keeps the protocol and changes only the
transport:

- prompts go to `/v1/completions` as text;
- the random token ids are detokenised with `/v1/token/decode`, and the real prompt length is counted with
  `/v1/token/encode`;
- the context length comes from `/v1/model`;
- token counts come from `usage` (`stream_options.include_usage`);
- AMD power is read from hwmon `power1_average`.

The rest is unchanged:

- prefill: 8K, 16K, 32K and 64K, 3 fresh prompts each, TTFT-based;
- decode: C = 1, 2, 3, 4, uncapped to natural EOS, 2 rounds each;
- C1 at 32K context.

Every completion ended with `stop`. The kit's `tools/needle.py` ran unmodified at depth 0.8, near the full context.
memwatch is `tools/memwatch-amd.sh`, with the kit's columns, reading VRAM from amdgpu sysfs.

| | 128K | 256K |
|---|---:|---:|
| Prefill 8K / 16K / 32K / 64K, median (tok/s) | 3,572 / 3,616 / 3,762 / 3,805 | 3,574 / 3,639 / 3,768 / 3,788 |
| Decode C1 / C2 / C3 / C4 aggregate (tok/s) | 102.9 / 104.5 / 104.3 / 105.1 | 104.9 / 107.3 / 106.4 / 105.1 |
| Decode C1 at 32K context (tok/s) | 100.7 | 105.1 |
| GPU power while decoding | ~263–270 W | ~268–272 W |
| Needle (kit `needle.py`, depth 0.8) | 129,507 tokens, pass | 259,067 tokens, pass |
| Peak VRAM, whole card incl. desktop (memwatch) | 21,617 MiB | 22,071 MiB |
| Peak host RAM drop (memwatch) | 4.22 GB | 4.33 GB |
| Swap | already in use, did not grow | already in use, did not grow |

C2–C4 aggregate equals C1 because the profile serves one request at a time (`max_batch_size: 1`) and the rest queue.
The launches first declared `host_ram_gb: 4`. These host RAM peaks went over that, so both now declare 5.

Files: `evidence/{128k,256k}/` holds `sweep.json`/`.log`, `needle.json`/`.log`, `memwatch.csv`, `server.log`, and
`free`/`rocm-smi` snapshots taken before each run. `evidence/probe.json`, `hw_bw.txt` and `nvme_rand.json` come from
`tools/kitrun.sh`.

## Kit submission files

`submission-128k.json` and `submission-256k.json` were assembled with the kit's `tools/make_submission.py`. The launch
is the registry launch JSON. `tools/validate.py` rejects them on four checks that don't apply to this submission:

- the target is not in the kit's `targets/` (it only has `qwen3.8-flash-next-offload`);
- the launch is a native install, not a Docker image pinned by digest;
- `launch.args` is the registry's command, not a Docker argv list;
- there is no reference panel for qwen4-35b-a3b. The panel fields are null, and quality comes from the lab gates and
  the needle.

## Registry lab

After `host_ram_gb` was raised to 5, `lab/lab.py try --on endpoint` re-ran both launches on the same install. Each run's
memwatch and probe are next to its evidence JSON in `lab/runs/`.

| Recipe | Gates | Decode | Prefill | Peak VRAM, whole card | Host RAM drop |
|---|---|---:|---:|---:|---:|
| 128K | 6/6 | 90.2 tok/s | 3,782 tok/s | 21,613 MiB | 2.23 GB |
| 256K | 6/6 | 92.6 tok/s | 3,708 tok/s | 22,200 MiB | 2.53 GB |

The lab's speed gate measures differently from the kit sweep: the lab uses a short chat with reasoning, and the kit
uses long uncapped completions. So their decode numbers are not comparable with each other.
