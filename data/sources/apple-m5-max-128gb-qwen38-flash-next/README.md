# Apple M5 Max 128 GB — Qwen3.8-Flash-Next (oMLX 0.8.0) owner-machine evidence

Owner-machine evidence for the three `qwen3.8-flash-next` oMLX 0.8.0 recipes in this PR:

- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-flash-next.omlx.128k.json` (lossless A16 prefill, TurboQuant 4-bit KV, 128K)
- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-flash-next.omlx.128k.a8-kv-uncompressed.json` (INT8 A8 prefill, uncompressed KV, 128K)
- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-flash-next.omlx.256k.a8-256k.json` (INT8 A8 prefill, TurboQuant 4-bit KV, 256K)

All five qualification proofs were run on the same Mac (`Mac17,6`, Apple M5 Max 18-core CPU / 40-core GPU, 128 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`), using `lab/lab.py try --on endpoint` at `335a3c24`.

## Recipe-kit parity note (macOS / Metal)

[`local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) (commit `ef9782c`) tools `probe.py` and `memwatch.sh` are Linux-only (`/proc/cpuinfo`, `/proc/meminfo`, `findmnt`), and `sweep.py` / `score_ref_panel.py` require SGLang's `/generate` and `token_ids_logprob` endpoints plus container digests (`repo@sha256:...`). Following upstream Apple Silicon precedent (`data/sources/apple-m1-max-32gb/`), this directory provides the macOS stand-ins:

- [`host.json`](host.json) — sanitized machine facts (stand-in for `probe.py`)
- [`pip-freeze.txt`](pip-freeze.txt) — pinned Python environment for the oMLX 0.8.0 venv
- `evidence/<run>/memwatch.jsonl` — 10 s macOS `vm_stat`, swap, server RSS, and free-disk telemetry parsed directly from the raw session logs (stand-in for `memwatch.sh`)
- `evidence/<run>/server.log` and `evidence/<run>/lab.log` — sanitized launch and gate logs (absolute paths replaced with `<workdir>` / `$HOME`)

### Compliance checks
- **No output caps:** Every launch sets `max_tokens` equal to `max_context_window` (`131072` / `262144`) and `thinking_budget_enabled: false`.
- **No clock/power/wired-limit modifications:** AC default power profile, `iogpu.wired_limit_mb=0`, zero swapout growth across all five runs.
- **Exact cryptographic pins:** Weights pinned to `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp@b1fed839da5132038abb0e09ebf626064b7f8e21` (107.7 GB on internal NVMe SSD); oMLX wheel pinned by SHA-256 (`b6f57914...`). Every committed `lab/runs/*.json` file hashes (without trailing newline) to its recipe's `proof[].log`, and every `proof[].launch_sha256` matches `lab.launch_hash(lab.render(recipe))` unchanged.

## Recorded proofs & memory telemetry

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Wired memory (start -> peak) | Peak server RSS | Swapouts delta |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `qwen3.8-flash-next.omlx.128k.json` | `sha256:befc1d4d57afb1af` | 106.2 | 2233 | 106,294 | 5.6 -> 86.5 GiB | 27.05 GiB | 0 |
| `qwen3.8-flash-next.omlx.128k.json` | `sha256:91f1085c0a6d9622` | 106.6 | 2362 | 106,294 | 5.2 -> 86.9 GiB | 25.05 GiB | 0 |
| `qwen3.8-flash-next.omlx.128k.a8-kv-uncompressed.json` | `sha256:9b2f0b00d2a70dc0` | 107.9 | 2768 | 106,294 | 7.4 -> 86.3 GiB | 25.75 GiB | 0 |
| `qwen3.8-flash-next.omlx.128k.a8-kv-uncompressed.json` | `sha256:2e3978c9edefde40` | 107.6 | 2740 | 106,294 | 5.5 -> 86.3 GiB | 23.22 GiB | 0 |
| `qwen3.8-flash-next.omlx.256k.a8-256k.json` | `sha256:5e90e224523c692e` | 103.2 | 2631 | 213,612 | 5.6 -> 91.3 GiB | 26.10 GiB | 0 |

*Note: On macOS unified memory, process RSS reflects only non-Metal host allocations; total Metal + system allocation is reflected in `wired_gib` (`vm_stat` Pages wired down). All three launches use `qwen4_ple_ssd_offload: true` (`mmap` PLE on internal NVMe SSD).*

## Planned overnight GPU follow-up (not modified here to preserve `launch_sha256`)

To avoid breaking the `launch_sha256` binding of the recorded proofs above without re-running on the GPU, the three `registry/launches/*.json` files were left unchanged in this update. An overnight GPU pass is scheduled to:
1. Add explicit measured `needs` (`host_ram_gb`, `disk_gb: 107.7`, `fast_storage: "nvme"`) and `setup` notes (including per-request `enable_thinking: false` / `reasoning_effort: "none"`) to each launch.
2. Re-qualify against current `main`'s `lab/lab.py` (with the updated `89f65222` reasoning gate) plus `local-ai-recipe-kit/tools/needle.py` and 1 Hz `memwatch.jsonl`.
