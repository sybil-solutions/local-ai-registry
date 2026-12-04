# Apple M5 Max 128 GB — Ornith-1.5-35B, Qwen3.8-27B (A16 & A8), and GLM-5.3-Flash 320B owner-machine evidence

Owner-machine evidence for the four Apple M5 Max 128 GB recipes in this PR:

- `registry/recipes/apple/apple-m5-max-128gb/ornith-1.5-35b-a3b.llama.cpp.256k.f16kv-b4096.json` (`llama.cpp` b12600 Metal, Q4_K_M, f16 KV, 256K)
- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-27b.omlx.256k.json` (oMLX 0.8.0, lossless A16 prefill, TurboQuant 4-bit KV, 256K)
- `registry/recipes/apple/apple-m5-max-128gb/qwen3.8-27b.omlx.256k.a8.json` (oMLX 0.8.0, INT8 A8 prefill, TurboQuant 4-bit KV, 256K)
- `registry/recipes/apple/apple-m5-max-128gb/glm-5.3-flash.omlx.128k.offload94-mtp6-aggr.json` (oMLX 0.8.0, oQ2e MTP, 94% resident MoE offload + `--memory-guard aggressive`, 128K)

All four qualification proofs were re-run end-to-end on the same Mac (`Mac17,6`, Apple M5 Max 18-core CPU / 40-core GPU, 128 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`), using current `main`'s `lab/lab.py try --on endpoint` (`f57651e9`, including the `89f65222` reasoning gate).

## Recipe-kit parity & compliance checks (macOS / Metal)

[`local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) (`ef9782c`) tools `probe.py` and `memwatch.sh` are Linux-only, and `sweep.py` / `score_ref_panel.py` require SGLang endpoints and container image digests. Following upstream Apple Silicon precedent (`data/sources/apple-m1-max-32gb/`), this directory provides the macOS equivalents alongside all four byte-identical `lab/runs/*.json` proof transcripts:

- [`host.json`](host.json) — sanitized machine facts (stand-in for `probe.py`)
- [`pip-freeze.txt`](pip-freeze.txt) — pinned Python environment for the oMLX 0.8.0 venv (`llama.cpp` b12600 uses the SHA-256-pinned official macOS arm64 tarball)
- `evidence/<run>/memwatch.jsonl` — 1 Hz macOS `vm_stat`, swap, server RSS, and free-disk telemetry across every 6-gate run (stand-in for `memwatch.sh`)
- `evidence/<run>/server.log` and `evidence/<run>/lab.log` — sanitized launch and gate logs (absolute paths replaced with `<workdir>` / `$HOME`)

### Compliance verification
- **Zero output caps:** `llama-server` runs uncapped (`-n` unset); all three oMLX 0.8.0 launches set `max_tokens == max_context_window` (`262144` for `qwen3.8-27b`, `131072` for `glm-5.3-flash`) and `thinking_budget_enabled: false`. The prior 32K cap on GLM-5.3-Flash (`offload90-tq4-mtp6`) has been replaced by `offload94-mtp6-aggr` (`max_tokens: 131072`, `--memory-guard aggressive`).
- **Explicit offload metadata:** `omlx-glm-5.3-flash-oq2e-mtp-offload94-mtp6-aggr-128k.json` declares `"needs"` (`host_ram_gb: 104`, `disk_gb: 103.0`, `fast_storage: "nvme"`) and `"setup"` notes for 94% MoE residency + ~6% NVMe streaming (measured `107.37 GiB` peak wired, `0` swapouts). All four launches include explicit `"setup"` notes.
- **80%-depth long-context needle (`kit_needle`):** Verified on `glm-5.3-flash` immediately after `lab.py` — **PASS** (`106,217` prompt tokens at `0.8` depth, exact recall `3450-2801`, `166.5s`).
- **Zero OS swapouts across all 4 runs:** Every 1 Hz `memwatch.jsonl` series recorded `swapouts_delta = 0`.

## Recorded proofs & 1 Hz memory telemetry (`lab@f57651e9`)

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Wired (`start -> peak`) | Peak server RSS | `dSwapout` | Samples |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `ornith-1.5-35b-a3b.llama.cpp.256k.f16kv-b4096.json` | `sha256:fd45185681db2ee2` | 124.5 | 806 | 213,570 | 5.39 -> 31.84 GiB | 31.18 GiB | 0 | 273 |
| `qwen3.8-27b.omlx.256k.json` | `sha256:ebbbe11dd65e7935` | 60.6 | 414 | 213,612 | 5.06 -> 42.62 GiB | 13.43 GiB | 0 | 613 |
| `qwen3.8-27b.omlx.256k.a8.json` | `sha256:91fe65f0df7305a2` | 54.5 | 492 | 213,612 | 5.08 -> 43.63 GiB | 15.62 GiB | 0 | 630 |
| `glm-5.3-flash.omlx.128k.offload94-mtp6-aggr.json` | `sha256:fb8151ee7786a699` | 31.7 | 618 | 93,437 | 6.20 -> 107.37 GiB | 12.59 GiB | 0 | 863 |
