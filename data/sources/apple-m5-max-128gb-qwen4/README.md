# Apple M5 Max 128 GB — `Qwen4-35B-A3B` Owner-Machine Evidence

Owner-machine evidence for 3 new Apple M5 Max 128 GB `Qwen4-35B-A3B` Metal NAX recipes (`Splash 1.7.6` + `RadixArk/Qwen4-35B-A3B-Dflash2` at 128K and 256K, and `mlx-serve 26.12.2` + native MTP + `--ple-gpu` at 256K):

- `registry/recipes/apple/apple-m5-max-128gb/qwen4-35b-a3b.splash.128k.ud-q4km-dflash2.json`
- `registry/recipes/apple/apple-m5-max-128gb/qwen4-35b-a3b.splash.256k.ud-q4km-dflash2.json`
- `registry/recipes/apple/apple-m5-max-128gb/qwen4-35b-a3b.mlx-serve.256k.oq4e-mtp-26122.json`

All 4 qualification proofs (`2/2` passes at 128K, `1/1` each at 256K) were run end-to-end on the same Mac (`Mac17,6`, Apple M5 Max 18-core CPU / 40-core GPU, 128 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`), using `lab/lab.py try --on endpoint` (`f57651e9`, identical to `main` `f353e786`).

## Evidence & Compliance Summary

- [`host.json`](host.json) — sanitized machine facts (macOS stand-in for Linux `probe.py`)
- `lab/runs/apple-m5-max-128gb.qwen4-35b-a3b.*.json` — all 4 byte-identical 6-gate qualification transcripts hashing directly to `proof[*].log`
- `evidence/splash176-udq4km-dflash2-256k/` & `evidence/mlxserve26122-oq4e-mtp-256k/` — 1 Hz macOS `memwatch.jsonl` (`0` OS swapouts), sanitized `server.log` / `lab.log`, and 80%-depth `222,906`-token `needle.json` passes
- `evidence/splash176-udq4km-dflash2-128k-pass{1,2}/` — sanitized `server.log`, `lab.log`, and `vm_stat` `memory.jsonl` (`0` OS swapouts across both passes)

### Compliance Verification
- **Zero output caps:** All launches run uncapped (`max_tokens` unlimited).
- **Zero OS swapouts across all runs:** Both 256K 1 Hz `memwatch.jsonl` series recorded `swapouts_delta = 0` (`44.42 GiB` and `46.97 GiB` peak wired out of `128 GB` unified memory); both 128K Splash passes also recorded `0` swapouts.
- **Exact cryptographic pins:** All HF model and drafter weights pinned to full 40-hex commit hashes (`unsloth/Qwen4-35B-A3B-GGUF@85a51187...`, `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21...`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053...`); `Splash 1.7.6` and `mlx-serve v26.12.2` release tarballs pinned by SHA-256.
- **80%-depth 256K needle (`kit_needle`):** Verified immediately after `lab.py` on both 256K recipes at **`222,906` prompt tokens** (`depth=0.8`, PASS `5117-4572` in `60.2s` on Splash 1.7.6 and `55.4s` on mlx-serve 26.12.2).

## Recorded Proofs & Memory Telemetry

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | Wired (`start -> peak`) | Peak RSS | `dSwapout` | Samples |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `qwen4-35b-a3b.splash.128k.ud-q4km-dflash2.json` *(pass 2 / pass 1)* | `sha256:d7175cc10bb3f8e6` / `sha256:394be716f12a820e` | **213.9** / 162.1 | **4,200** / 4,251 | 106,264 | `vm_stat` verified | — | 0 | 4 (10s) |
| `qwen4-35b-a3b.splash.256k.ud-q4km-dflash2.json` | `sha256:dcc35499d2935533` | **147.5** | **3,695** | 213,582 | 5.99 -> 44.42 GiB | 12.51 GiB | 0 | 131 (1 Hz) |
| `qwen4-35b-a3b.mlx-serve.256k.oq4e-mtp-26122.json` | `sha256:a854b91c862669ef` | **134.5** | **4,131** | 213,582 | 5.78 -> 46.97 GiB | 31.77 GiB | 0 | 152 (1 Hz) |
