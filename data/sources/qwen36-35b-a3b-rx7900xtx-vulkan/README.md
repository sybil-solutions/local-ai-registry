# Qwen3.6-35B-A3B on one RX 7900 XTX 24 GB — llama.cpp Vulkan, 262,144 tokens

Evidence for `registry/recipes/amd/rx-7900-xtx-24gb/qwen3.6-35b-a3b.llama.cpp.256k.json`, beyond the two `lab.py try`
records in `lab/runs/` that back its proofs. A third run, two days later, is in `evidence/lab-run-3/` with its probe and
memwatch; it is not a third proof because a recipe stays under `MAX_RECIPE_BYTES` (1,024). Launch: `registry/launches/llama.cpp-qwen3.6-35b-a3b-iq4-xs-mtp-vulkan-256k-rx-7900-xtx.json`
(llama.cpp b12905 Windows Vulkan x64, `unsloth/Qwen3.6-35B-A3B-MTP-GGUF@5bc3e238` UD-IQ4_XS, q8_0 K/V, MTP depth 3,
one slot). Native Windows 11, no Docker, WSL or system ROCm.

## Three lab runs, same launch

| | 2026-12-01 22:15Z | 2026-12-01 23:04Z | 2026-12-03 03:10Z |
|---|---:|---:|---:|
| gates | 6/6 | 6/6 | 6/6 |
| decode (speed gate) | 216.3 tok/s | 171.8 tok/s | 195.4 tok/s |
| prefill (context gate, 213,570-token prompt) | 859 tok/s | 857 tok/s | 822 tok/s |
| recall | `58213` | `58213` | `58213` |
| GPU memory peak | 23,386 MiB | 23,378 MiB | 23,240 MiB |

All three records carry `launch_sha256 0b3a7120f5c44a7b632457ea116e57bb9a34776c09d9ba4ce86edbdf2f9e0b6e`. The decode spread
is the speed gate's design: an uncapped streamed story at temperature 0.8, so length and MTP draft acceptance vary
(acceptance 0.61–0.86 per request in `evidence/server-lab3.log`).

## The kit's speed protocol

`evidence/sweep.json`: the recipe kit's `tools/sweep.py`, unchanged, against the launch above through the kit's
llama.cpp adapter (`tools/llamacpp_sglang_shim.py`, recipe-kit PR #35), which sends prompts as token ids and streams
SGLang-shaped chunks. Unique prompts, 3 reps per prefill length, 2 per decode level, natural-length answers, all
`finish: stop`.

| prefill (median of 3) | 8,192 | 16,384 | 32,768 | 65,536 |
|---|---:|---:|---:|---:|
| tok/s | 3,654.3 | 3,310.4 | 2,718.0 | 1,931.5 |

| decode | C1 | C1 @ 32k context |
|---|---:|---:|
| tok/s (median of 2) | 192.72 | 180.74 |

The sweep also ran C2–C4, but the launch serves one slot (`-np 1`), so those requests queue rather than run
concurrently. Their numbers are in the file and are not a concurrency result.

## Tuning, one knob at a time

Same launch with one change. Kit sweep at 32,768-token prefill and C1 decode (2 reps each). GPU peak is the memwatch
maximum while that server was up (sweep contexts ≤ 64K, not the full window).

| variant | prefill 32k | decode C1 | decode C1 @ 32k | GPU peak | verdict |
|---|---:|---:|---:|---:|---|
| **recipe** (MTP 3, `-ub 1024`) | 2,718.0 | 192.73 | 180.74 | 22,880 MiB | kept |
| MTP off | 2,953.6 | 145.58 | 127.22 | 20,891 MiB | MTP adds +32 % decode |
| `--spec-draft-n-max 2` | 2,602.9 | 194.26 | 171.08 | 22,498 MiB | equal C1, slower at 32k |
| `--spec-draft-n-max 4` | 2,552.4 | 171.71 | 157.69 | 22,546 MiB | slower |
| `-ub 512` | 2,274.8 | 196.44 | 180.38 | 21,859 MiB | −16 % prefill |
| `-ub 2048` | 2,903.1 | 191.72 | 175.17 | 22,873 MiB | +7 % prefill, untested at the full window with 1.2 GB headroom |
| recipe, repeated | 2,688.3 | 197.64 | 178.25 | 22,496 MiB | run-to-run spread |

No variant beat the recipe by more than run-to-run spread on decode, so the launch is unchanged. Argument lists for
every variant are in `evidence/tuning/args-*.txt`.

## Files

| file | what |
|---|---|
| `evidence/lab-run-3/` | third `lab.py try` record (6/6, same `launch_sha256`) with its probe and memwatch |
| `evidence/sweep.json` | full kit sweep of the recipe |
| `evidence/tuning/sweep-*.json`, `args-*.txt` | one sweep and argv per tuning variant |
| `evidence/memwatch.csv` | `t,mem_available_gb,swap_used_gb,gpu_used_mib` every 3 s across the sweep, tuning and third lab run |
| `evidence/server-lab3.log` | llama-server log of the third lab run |

## Not here

No `tools/make_submission.py` file: `tools/validate.py` requires a Docker image digest and a score against the
Qwen3.8-Flash-Next reference panel, neither of which exists for a native Windows llama.cpp launch of this model.
