# Qwen3.6-35B-A3B on one RX 7900 XTX 24 GB — llama.cpp Vulkan, 262,144 tokens

Evidence for `registry/recipes/amd/rx-7900-xtx-24gb/qwen3.6-35b-a3b.llama.cpp.256k.json`, beyond the two `lab.py try`
records in `lab/runs/` that back its proofs. Launch: `registry/launches/llama.cpp-qwen3.6-35b-a3b-iq4-xs-mtp-vulkan-256k-rx-7900-xtx.json`
(llama.cpp b12905 Windows Vulkan x64, `unsloth/Qwen3.6-35B-A3B-MTP-GGUF@5bc3e238` UD-IQ4_XS, q8_0 K/V, MTP depth 3,
one slot). Native Windows 11, no Docker, WSL or system ROCm.

The command has no `--device` flag. On a machine that also has an integrated GPU, Vulkan's device order is not fixed
between boots, so an index such as `Vulkan0` can point at the integrated GPU. Without the flag llama.cpp's Vulkan backend
picks the discrete card by itself; `evidence/gpu-adapters/` shows the RX 7900 XTX holding the model (23.2 GB dedicated)
and the integrated GPU's dedicated memory at 5 MiB or less through both lab runs and the sweep. The integrated GPU's shared-memory counter reads about 1.1 GB while the server
runs; it reads the same with `--device Vulkan1` (the RX 7900 XTX on that boot) set explicitly, so it does not come from
where the model is placed.

## Two lab runs, same launch

| | 2026-12-09 00:53:55Z | 2026-12-09 00:58:57Z |
|---|---:|---:|
| gates | 6/6 | 6/6 |
| decode (speed gate) | 194.4 tok/s (3,633 tok / 18.7 s) | 197.6 tok/s (4,169 tok / 21.1 s) |
| prefill (context gate) | 865 tok/s (213,570 tok / 246.9 s) | 863 tok/s (213,570 tok / 247.5 s) |
| recall | `58213` | `58213` |
| reasoning | 2,390 thinking chars, answer `130` | 1,260 thinking chars, answer `130` |
| tools | `get_weather{"city":"Paris"}`, no repeat calls | same, no repeat calls |
| GPU memory peak (whole card) | 23,259 MiB | 23,259 MiB |

Both records carry `launch_sha256 140c4327971a272fbb2f5b404b215fd8efcebe328854f5879df64282576b4d4d`; each has its
`probe.json` and `memwatch.csv` next to it in `lab/runs/`, and its server log is `evidence/lab-server-<run>.log`. The speed
gate streams an uncapped story at temperature 0.8, so its length and the MTP draft acceptance vary from run to run.

## The kit's protocol

`evidence/sweep.json`: the recipe kit's `tools/sweep.py` @ `ef9782c`, unchanged, against this launch through the kit's
llama.cpp adapter (`tools/llamacpp_sglang_shim.py`, recipe-kit PR #35), which sends prompts as token ids and streams
SGLang-shaped chunks. Unique prompts, 3 reps per prefill length, 2 per decode level, natural-length answers, every
completion `finish: stop`.

| prefill (median of 3) | 8,192 | 16,384 | 32,768 | 65,536 |
|---|---:|---:|---:|---:|
| tok/s | 3,833.2 | 3,488.9 | 2,847.7 | 2,042.5 |

| decode | C1 | C1 @ 32k context |
|---|---:|---:|
| tok/s (median of 2) | 190.51 | 176.78 |

The sweep also ran C2–C4, but the launch serves one slot (`-np 1`), so those requests queue rather than run
concurrently. Their numbers are in the file and are not a concurrency result.

`evidence/needle.json`: the kit's `tools/needle.py`, unmodified, against the engine port at depth 0.8: a
**260,137-token** prompt (99.2 % of the window), answer `6588-4162`, pass, 347 s, completion not capped.

`submission-256k.json` was built with the kit's `tools/make_submission.py` from the probe, sweep, needle, memwatch and the
registry launch above. The kit's `tools/validate.py` rejects it (`evidence/validate.txt`) on four checks that do not apply to
a native Windows llama.cpp launch of this model: the target is not in the kit's `targets/` (it only has
`qwen3.8-flash-next-offload`); the launch is a host install, not a Docker image pinned by digest; the launch is the
registry's `command` list rather than the kit's `args`; and there is no reference panel for `qwen3.6-35b-a3b`, so the panel
fields are null and quality comes from the six lab gates and the needle. `tools/hw_bw.py` (PyTorch CUDA/XPU only) and
`tools/nvme_rand.py` (for models with a disk-resident n-gram table) do not apply: this launch keeps everything on the card.

## Tuning, one knob at a time (earlier launch)

Run on 2026-12-03 against the earlier freeze of this launch, which was identical except for `--device Vulkan0` (the
RX 7900 XTX on that boot). Kit sweep at 32,768-token prefill and C1 decode (2 reps each).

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
every variant are in `evidence/earlier-launch/tuning/args-*.txt`.

## Earlier launch

`evidence/earlier-launch/` keeps the three `lab.py try` records of the earlier freeze (2026-12-01 22:15Z and 23:04Z,
2026-12-03 03:10Z; all 6/6, 216.3 / 171.8 / 195.4 tok/s decode, 859 / 857 / 822 tok/s prefill, `58213` recalled from
213,570 tokens, GPU peaks 23,386 / 23,378 / 23,240 MiB) with their probes and memwatch logs, its kit sweep and memwatch,
and the tuning sweeps. Their `launch_sha256` is `0b3a7120…` because the command still carried `--device Vulkan0`; the
numbers agree with the current launch's.

## Files

| file | what |
|---|---|
| `submission-256k.json` | kit submission file (`make_submission.py`) |
| `evidence/sweep.json`, `sweep-memwatch.csv`, `sweep-server.log` | kit sweep of the launch, its memory log and server log |
| `evidence/needle.json`, `needle-memwatch.csv`, `needle-server.log` | kit needle at 260,137 tokens |
| `evidence/lab-server-*.log` | server logs of the two lab runs |
| `evidence/gpu-adapters/typeperf-*.csv` | Windows GPU adapter counters (dedicated and shared, every adapter, 1 s) for both lab runs and the sweep |
| `evidence/validate.txt` | the kit's `validate.py` output |
| `evidence/earlier-launch/` | records, sweep and tuning of the earlier freeze (see above) |

Memory logs: `t,mem_available_gb,swap_used_gb,gpu_used_mib`, one sample every 5 s (median gap; the tool sleeps 3 s and
reading the Windows counters takes the rest). `gpu_used_mib` is the whole card including the desktop.
