# Apple M5 Max 128 GB — Ornith-1.5-35B, Qwen3.8-27B (A16 & A8), and GLM-5.3-Flash 320B owner-machine evidence

Owner-machine evidence for the four Apple M5 Max 128 GB recipes in this PR:

- `registry/recipes/apple/apple-m5-max-128gb/ornith-1.5-35b-a3b.llama.cpp.256k.f16kv-b4096.json` (`llama.cpp` b12600 Metal, Q4_K_M, f16 KV, 256K)
- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-27b.omlx.256k.json` (oMLX 0.8.0, lossless A16 prefill, TurboQuant 4-bit KV, 256K)
- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-27b.omlx.256k.a8.json` (oMLX 0.8.0, INT8 A8 prefill, TurboQuant 4-bit KV, 256K)
- `registry/recipes/apple/apple-m5-max-128gb/glm-5.3-flash.omlx.128k.offload90-tq4-mtp6.json` (oMLX 0.8.0, oQ2e MTP, 90% resident MoE offload, 128K)

All five qualification proofs were run on the same Mac (`Mac17,6`, Apple M5 Max 18-core CPU / 40-core GPU, 128 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`), using `lab/lab.py try --on endpoint` at `335a3c24`.

## Recipe-kit parity note (macOS / Metal)

[`local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) (`ef9782c`) tools `probe.py` and `memwatch.sh` are Linux-only, and `sweep.py` / `score_ref_panel.py` require SGLang endpoints and container image digests. Following upstream Apple Silicon precedent (`data/sources/apple-m1-max-32gb/`), this directory provides the macOS equivalents:

- [`host.json`](host.json) — sanitized machine facts (stand-in for `probe.py`)
- [`pip-freeze.txt`](pip-freeze.txt) — pinned Python environment for the oMLX 0.8.0 venv (`llama.cpp` b12600 uses the SHA-256-pinned official macOS arm64 tarball)
- `evidence/<run>/memwatch.jsonl` — 10 s macOS `vm_stat`, swap, server RSS, and free-disk telemetry parsed from the raw session logs (stand-in for `memwatch.sh`)
- `evidence/<run>/server.log` and `evidence/<run>/lab.log` — sanitized launch and gate logs (absolute paths replaced with `<workdir>` / `$HOME`)

## Recorded proofs & memory telemetry

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Wired memory (start -> peak) | Peak server RSS | Swapouts delta |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `ornith-1.5-35b-a3b.llama.cpp.256k.f16kv-b4096.json` | `sha256:830057ca20196d5c` | 125.4 | 836 | 213,570 | 31.8 -> 31.9 GiB | 31.48 GiB | 0 |
| `ornith-1.5-35b-a3b.llama.cpp.256k.f16kv-b4096.json` | `sha256:3ec254decc16846f` | 126.5 | 839 | 213,570 | 31.9 -> 31.9 GiB | 31.47 GiB | 0 |
| `qwen3.8-27b.omlx.256k.json` | `sha256:14e388e5df299a9f` | 54.2 | 432 | 213,612 | 5.5 -> 38.9 GiB | 9.45 GiB | 0 |
| `qwen3.8-27b.omlx.256k.a8.json` | `sha256:01a86af6fe3feec2` | 72.9 | 486 | 213,612 | 6.1 -> 39.8 GiB | 9.45 GiB | 0 |
| `glm-5.3-flash.omlx.128k.offload90-tq4-mtp6.json` | `sha256:9a564eab32e2cd54` | 32.3 | 566 | 93,437 | 5.5 -> 102.9 GiB | 10.54 GiB | 0 |

*Notes:*
- *For the two `ornith-1.5-35b-a3b` runs, `memory.jsonl` sampling started immediately after `llama-server` finished loading weights (~31.8 GiB already wired/resident); swapouts delta remained `0` across the entire 6-gate run.*
- *For `ornith-1.5-35b-a3b` and both `qwen3.8-27b` launches, there are no output caps (`llama-server` uncapped; oMLX `max_tokens: 262144` == `max_context_window`, `thinking_budget_enabled: false`) and no disk offload.*

## Compliance disclosure & scheduled overnight GPU rework

During our recipe-kit compliance audit we identified two gaps specifically on `omlx-glm-5.3-flash-oq2e-mtp-offload90-tq4-mtp6-128k.json`:
1. `model_settings.json` sets `"max_tokens": 32768` (below `"max_context_window": 131072`) — while the lab's speed/context gates never approached 32K output tokens, `local-ai-recipe-kit` (`PROMPT.md` Rule 2) and `CONTRIBUTING.md` disallow output-length caps.
2. The launch enables `moe_expert_offload_enabled: true` (90% resident, ~10% experts streamed from internal NVMe SSD; 103 GiB checkpoint, 102.9 GiB peak wired) without an explicit `needs` block (`host_ram_gb`, `disk_gb`, `fast_storage: "nvme"`).

We intentionally left the launch JSON untouched in this non-GPU update so `proof.launch_sha256` remains cryptographically bound to the recorded run. An **overnight GPU re-qualification** is scheduled to:
- Raise GLM-5.3-Flash `max_tokens` from `32768` to `131072` and add measured `needs` + `setup`.
- Re-qualify GLM-5.3-Flash (and run current-lab `89f65222` reasoning-probe confirmation passes on `ornith-1.5-35b-a3b` and `qwen3.8-27b`) with 1 Hz `memwatch.jsonl` and update this PR once complete.
