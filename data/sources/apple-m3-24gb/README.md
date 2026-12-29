# Apple M3 24 GB — owner-machine evidence

Owner-machine evidence for the new hardware card `registry/cards/apple/apple-m3-24gb.json` and its first qualified
recipe, `registry/recipes/apple/apple-m3-24gb/qwen3.5-9b.omlx.128k.mlx-4bit-llm.json` (#578), which carries two
independent six-gate passes.

Both passes used the existing launch `omlx-qwen3.5-9b-mlx-4bit-llm-080-128k` unchanged (oMLX 0.8.0, MLX 4-bit, 128K),
the same launch as `apple-m1-pro-16gb/qwen3.5-9b.omlx.128k.mlx-4bit-llm.json`: the engine pin `@232c8f944530` and the
proofs' `launch_sha256` are the same as that recipe's, so this PR adds no launch.

They ran on a `Mac15,12` (MacBook Air 13-inch, M3, fanless; 8-core CPU, 10-core GPU, 24 GB unified memory, 100 GB/s
nominal), macOS 27.2.1 `26B131`, on AC power with Low Power Mode off and the default GPU wired-memory cap
(`iogpu.wired_limit_mb=0`), using `lab/lab.py try --on endpoint` at `main` `2c223663`, each against a freshly started
server.

## Files

Following `data/sources/apple-m1-pro-16gb/`:

- [`host.json`](host.json): sanitized machine facts (stand-in for the recipe kit's Linux-only `probe.py`)
- `lab/runs/apple-m3-24gb.qwen3.5-9b.omlx-qwen3.5-9b-mlx-4bit-llm-080-128k.128k.20261206T013358.json` and
  `…20261206T023512.json`: the raw six-gate transcripts, each hashing (without trailing newline) to one of the recipe's
  `proof[].log` values
- `evidence/<run>/server.log` and `evidence/<run>/lab.log`: the launch and gate logs of each pass (absolute paths
  replaced with `<workdir>`)
- `evidence/<run>/memwatch.jsonl`: macOS `vm_stat`, swap, server RSS and free-disk telemetry every 5 s (stand-in for
  `memwatch.sh`), plus `thermal_pressure` (`com.apple.system.thermalpressurelevel`: 0 nominal, 1 moderate, 2 heavy)

## Compliance

- **No output caps:** `max_tokens` equals `max_context_window` (131072) and `thinking_budget_enabled` is false, as the
  launch sets them.
- **No clock, power or wired-limit changes:** AC power, default profile, `iogpu.wired_limit_mb=0`.
- **Exact pins:** weights `mlx-community/Qwen3.5-9B-MLX-4bit@938d8919941c6e7efd3c7150eff7fe9d12afa631`; the oMLX 0.8.0
  wheel pinned by SHA-256. Both proofs' `launch_sha256` match `lab.launch_hash(lab.render(recipe))`.
- **Only the recipe's model served:** `--no-hf-cache` and an isolated `HF_HOME`, as in the launch; `/v1/models` listed
  only `Qwen3.5-9B-MLX-4bit` (`max_model_len` 131072).

## Result

| Pass | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Memory telemetry (`memwatch.jsonl`) | Thermal samples (0 / 1 / 2) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1 (`20261206T013358`) | `sha256:99e5d77bfc873062` | 18.7 | 68 | 106,252 | wired 3.04 -> 14.35 GiB; RSS 3.86 GiB; dSwapout 0 (468 samples) | 37 / 252 / 179 |
| 2 (`20261206T023512`) | `sha256:aea17e2f9fbab6d1` | 18.1 | 84 | 106,252 | wired 2.95 -> 14.27 GiB; RSS 5.41 GiB; dSwapout 0 (360 samples) | 0 / 207 / 153 |

Both context gates answered `58213`. The speed gates' 30 s windows counted 562 and 545 tokens; each answer then ran to
its natural end, 10,768 tokens in 590.8 s (18.2 tok/s by the server's log) and 6,949 tokens in 400.9 s (17.4 tok/s),
so the rate held well past the window. Each prefill figure is the context request's prompt tokens over its whole time,
which includes the answer (6,768 tokens in pass 1, 3,976 in pass 2).

## Cooling, and runs that wrote no recipe

The MacBook Air has no fan, and under this load it reaches heavy thermal pressure within minutes. For both passes it
sat on a desk with part of its underside over the edge, cooled from below by a desk fan (in pass 1 the fan was switched
on a few minutes into the run). Thermal pressure was still moderate or heavy for most of each run; during the speed
windows it moved between moderate and heavy in pass 1 and stayed moderate in pass 2. Clocks, power settings and the
wired-memory limit were not changed.

An earlier run of the same launch, on the same day, with other applications using the CPU and GPU and without the fan,
passed load, chat, reasoning, tools and context (106,252 tokens, `58213`) but measured 13.4 tok/s in the speed window
(13.6 tok/s over its whole 12,331-token answer), so it wrote no recipe. In the two passes, with the machine otherwise
idle, the cold chat and reasoning requests ran at 18.3 to 18.8 tok/s. No base M3 with a fan was measured.

One attempt between the two passes was stopped by hand: it passed load, then its chat-gate answer to "Name three
primary colors, comma separated." was still generating after 19 minutes (the same question took 79 to 121 s in the
passes). With output uncapped, it would have run until the lab's one-hour request timeout. The next attempt, against a
fresh server, is pass 2.

For comparison, the same launch on the M1 Pro 16 GB (200 GB/s) measured 33.7 tok/s decode and 120 tok/s prefill. The
base M3 has half its memory bandwidth and a 10-core GPU.
