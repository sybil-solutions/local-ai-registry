# Apple M4 Max 36 GB: owner-machine evidence for Splash (GGUF) recipes

Owner-machine evidence for the Splash recipes on `registry/cards/apple/apple-m4-max-36gb.json`.
Produced on the same Mac (Apple M4 Max, 36 GB unified memory, macOS 27.3 build 26C62) by
`lab/lab.py try --on endpoint` against a `splash serve` started from the frozen launch, with the
shared Splash router (`http://127.0.0.1:8010`) ejected for the duration of each run so the
measured server was the only engine on the GPU.

## Shared tooling (this directory)

| file | role |
|---|---|
| `memwatch.py` | 1 Hz sampler: engine pid RSS/footprint, `vm_stat` free/wired/compressed, swapouts, `iogpu.wired_limit_mb`, as JSON lines (`memwatch.jsonl` per recipe dir) |
| `run-lab-driver.py` | what ran both recipes: unpacks the pinned Splash tarball into a scratch dir, symlinks the weights from the local HF cache into `--model-dir` / `--draft-model` / `--mmproj` paths, starts the launch `command`, checks `/health` + `/tokenize`, runs `lab/lab.py try … --on endpoint`, keeps `server.log`, `memwatch.jsonl`, `smoke.log`, `host-at-start.txt`, `lab-try.log` |

The engine is the **incoai/splash 1.9.0** macOS arm64 tarball
(`splash-1.9.0-arm64-macos26.tar.gz`, sha256 `96a41123b4618e9023dbea8360a407200884be4b99f16c18652344a395a8bfe3`,
also the Homebrew `incoai/tap/splash` 1.9.0 bottle; the `engine/splash` binary inside hashes to
`ff18986f1a4a84e695a71f76072e525c11ccf317e3bfbd9b2137656b99c068e9`). The tarball layout matches the
launch `command` prefix `splash-1.9.0-arm64-macos26/`: `python/bin/python3 -s -u install/launcher.py serve …`.

No sysctl: Splash sets its own GPU budget, and the launch carries `sysctl: {}`. `host-at-start.txt`
records `iogpu.wired_limit_mb: 0` and `hw.memsize: 38654705664` on this Mac. Splash caps itself at
this card's Metal recommended working set less its margin — **27.1 GiB** (server log:
`--max-memory capped: its 33.0 GiB exceed the most it can set on this Mac, 27.1 GiB`).

## Per-recipe evidence

### `qwen4-35b-a3b.splash.1024k`: `qwen4-35b-a3b/`

- Run record: `data/lab-runs/apple-m4-max-36gb.qwen4-35b-a3b.splash-qwen4-35b-a3b-ud-q4-k-m-dflash2-1024k-m4-max-36gb.1024k.20261220T223001.6bt8ugis.json`.
  Whole-file sha256 `e30373fa0d0a7990340ce2ba20193251e653c90d3641e2c2c5e96e2f4378fdbc`; the payload without
  its trailing newline hashes to `eabddc3828e567d471a90bbd98e2a28f63fa3d590e0fbca4262716d2e3f32a88`, which is
  the recipe's `proof.log` (`sha256:eabddc3828e567d4`). Copied byte-identical from `lab/runs/`.
- Run window: 2026-12-20 15:11:08 to 15:30:01 MST (22:11:08 to 22:30:01 UTC). Covered by
  `memwatch.jsonl` (1,006 samples at 1 Hz), `server.log`, `lab-try.log`, `smoke.log` and
  `host-at-start.txt` (argv equals the launch `command`).
- Gates: load, chat, reasoning, tools, context, speed — all 6 passed. Context: **884,701** prompt
  tokens answered `58213` in 1,104.4 s (server: `TTFT of request 5: 1.10283e+06 ms, own prefill 1.1021e+06`).
  Decode **90.3 tok/s** (1,227 tokens in a 13.6 s window, tokenizer-counted), prefill **801 tok/s**
  (context gate: prompt tokens over the whole request's seconds). Speculative decoding detected:
  `--draft-model models/incoai-Qwen4-35B-A3B-DFlash2-c5a91526`.
- Memory (`memwatch.jsonl`): engine footprint peaked at **26.0 GiB** (RSS 2.82 GiB), min free 0.07 GiB,
  peak compressed 4.36 GiB, peak wired 28.87 GiB, swapouts +64,776 pages over the run. All within the
  27.1 GiB working set plus system compression; no request was refused.
- Weights: `unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c` `UD-Q4_K_M` (2 shards,
  23,664,328,800 + 11,520,258,240 bytes) + `mmproj-BF16.gguf` (902,822,144 bytes); draft
  `incoai/Qwen4-35B-A3B-DFlash2@c5a9152602aa9af9165e518f1df3aa09688217fe` (config.json + model.safetensors
  790,326,328 bytes). All symlinked from the local HF cache / `~/.hermes/models/drafts`.
- Server: `Ready · unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M · context 1024K · http://127.0.0.1:8080`;
  readiness 12 s after start; KV cache nvfp4, cached states int8, activations bf16, weights original.

Provenance note: `proof.launch_sha256` (`88c5d46456f7a236dbb3bec7f98facd67a7d4aba2d075d737add1c454308e147`)
binds the launch only. These logs are tied to the run by their timestamps (inside the run window) and by
the argv in `host-at-start.txt`, not by hash.

### `muse-glimmer-1.5-30b.splash.256k`: `muse-glimmer-1.5-30b/`

- Run record: `data/lab-runs/apple-m4-max-36gb.muse-glimmer-1.5-30b.splash-muse-glimmer-1.5-30b-ud-q4-k-xl-dflash2-256k-m4-max-36gb.256k.20261220T233622.11g5kf5v.json`.
  Whole-file sha256 `345187a6effe7a76d3c307ad46ff787aaa453b8281fdb5e9f8fd21b5572acc0a`; the payload without its
  trailing newline hashes to `2786a827d8e10a944929b2eacdfafe255be41ae4806e2d6d71ed98fcdb18ab4e` = the recipe's
  `proof.log` (`sha256:2786a827d8e10a94`).
- Run window: 2026-12-20 16:20:41 to 16:36:22 MST (23:20:41 to 23:36:22 UTC). Covered by `memwatch.jsonl`
  (820 samples at 1 Hz), `server.log`, `lab-try.log`, `smoke.log`, `host-at-start.txt`.
- Gates: load, chat, reasoning, tools, context, speed — all 6 passed. Context: **175,579** prompt tokens
  answered `58213` in 849.6 s (server: `TTFT of request 5: 846171 ms`). Decode **22.5 tok/s** (676 tokens in
  a 30.1 s window, tokenizer-counted), prefill **207 tok/s**. Speculative decoding: `--draft-model
  models/meta-models-Muse-Glimmer-1.5-30B-assistant-f8417c12` (BF16 DFlash2 assistant).
- Memory (`memwatch.jsonl`): engine footprint peaked at **22.0 GiB** (RSS 3.12 GiB), min free 0.08 GiB, peak
  compressed 4.16 GiB, peak wired 24.29 GiB, **swapouts flat** over the run.
- Weights: `unsloth/Muse-Glimmer-1.5-30B-GGUF@ed6648bec6218743a833b54606b4ab8a6fce0d87`
  `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15,686,273,120 bytes) + `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  (1,664,293,824 bytes); draft `meta-models/Muse-Glimmer-1.5-30B-assistant@f8417c127ef82fd30337acd210ea2a89c9f9f65c`
  (`model.safetensors` 5,544,328,424 bytes). Symlinked from the local HF cache / `~/.hermes/models/muse-glimmer-1.5`.
- Server: `Ready · unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL · context 256K` 35 s after start (ANE FFN split
  setup), KV cache bf16, activations bf16, weights original.

Not offered: a **512K** Muse variant was launched twice and stopped both times — the bf16 KV cache for 524,288
tokens pushes the engine past the 27.1 GiB working set (swap 4.99 of 6 GB used, 22% memory free, prefill of the
352k-token context prompt stopped making progress). Its launch file is not in this tree. With `--disable-ane` the
same 175k-token prefill took 1,443 s (122 tok/s) instead of 846 s (207 tok/s), so the launch keeps the default
Neural Engine FFN split.

Provenance note: `proof.launch_sha256` (`1746ae70268180904c61a62f31ba0aae76c7a63e68d0ced1ba125b705a8a879c`)
binds the launch only; logs are tied by timestamps inside the run window and the argv in `host-at-start.txt`.
