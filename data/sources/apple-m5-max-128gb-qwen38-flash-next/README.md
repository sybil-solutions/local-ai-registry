# Apple M5 Max 128 GB — Qwen3.8-Flash-Next (oMLX 0.8.0) owner-machine evidence

Owner-machine evidence for the three `qwen3.8-flash-next` oMLX 0.8.0 recipes in this PR:

- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-flash-next.omlx.128k.json` (lossless A16 prefill, TurboQuant 4-bit KV, 128K)
- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-flash-next.omlx.128k.a8-kv-uncompressed.json` (INT8 A8 prefill, uncompressed KV, 128K)
- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-flash-next.omlx.256k.a8-256k.json` (INT8 A8 prefill, TurboQuant 4-bit KV, 256K)

All three qualification proofs were run on the same Mac (`Mac17,6`, Apple M5 Max 18-core CPU / 40-core GPU, 128 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`), using `lab/lab.py try --on endpoint` at `f57651e9` (including the stricter `89f65222` reasoning gate).

## Recipe-kit parity note (macOS / Metal)

[`local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) (commit `ef9782c`) tools `probe.py` and `memwatch.sh` are Linux-only (`/proc/cpuinfo`, `/proc/meminfo`, `findmnt`), and `sweep.py` / `score_ref_panel.py` require SGLang's `/generate` and `token_ids_logprob` endpoints plus container digests (`repo@sha256:...`). Following upstream Apple Silicon precedent (`data/sources/apple-m1-max-32gb/`), this directory provides the macOS stand-ins:

- [`host.json`](host.json) — sanitized machine facts (stand-in for `probe.py`)
- [`pip-freeze.txt`](pip-freeze.txt) — pinned Python environment for the oMLX 0.8.0 venv
- `evidence/<run>/memwatch.jsonl` — 1 Hz macOS `vm_stat`, swap, server RSS, and free-disk telemetry (stand-in for `memwatch.sh`)
- `evidence/<run>/server.log` and `evidence/<run>/lab.log` — sanitized launch and gate logs (absolute paths replaced with `<workdir>` / `$HOME`)

### Compliance checks
- **No output caps:** Every launch sets `max_tokens` equal to `max_context_window` (`131072` / `262144`) and `thinking_budget_enabled: false`.
- **Explicit offload metadata:** Every launch declares measured `"needs"` (`host_ram_gb`, `disk_gb: 107.7`, `fast_storage: "nvme"` for `qwen4_ple_ssd_offload: true`) and `"setup"` notes (including per-request `enable_thinking=false` / `reasoning_effort='none'`).
- **No clock/power/wired-limit modifications:** AC default power profile, `iogpu.wired_limit_mb=0`.
- **Exact cryptographic pins:** Weights pinned to `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp@b1fed839da5132038abb0e09ebf626064b7f8e21` (107.7 GB on internal NVMe SSD); oMLX wheel pinned by SHA-256 (`b6f57914...`). Every committed `lab/runs/*.json` file hashes (without trailing newline) to its recipe's `proof[].log`, and every `proof[].launch_sha256` matches `lab.launch_hash(lab.render(recipe))`.

## Recorded proofs, needle recall & 1 Hz memory telemetry (`lab@f57651e9`)

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Lab Context | 80%-Depth Needle (`kit_needle`) | Wired Memory (start -> peak) | Peak Server RSS | Swapouts Delta |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `qwen3.8-flash-next.omlx.128k.json` | `sha256:c493e7c87992ea3e` | 95.7 | 2357 | 106,294 | PASS (`116,819` tok, `49.7s`) | 5.0 -> 86.7 GiB | 59.02 GiB | 0 |
| `qwen3.8-flash-next.omlx.128k.a8-kv-uncompressed.json` | `sha256:3ef304317e9dc99c` | 106.4 | 2775 | 106,294 | PASS (`116,819` tok, `43.7s`) | 4.9 -> 86.8 GiB | 54.28 GiB | 0 |
| `qwen3.8-flash-next.omlx.256k.a8-256k.json` | `sha256:e23fafc22c26cc04` | 101.9 | 2644 | 213,612 | PASS (`233,529` tok, `90.5s`) | 4.9 -> 91.5 GiB | 54.55 GiB | 4,224 (~66 MiB) |

*Note: On macOS unified memory, process RSS reflects non-Metal host allocations; total Metal + system allocation is reflected in `wired_gib` (`vm_stat` Pages wired down). All three launches use `qwen4_ple_ssd_offload: true` (`mmap` PLE on internal NVMe SSD).*
