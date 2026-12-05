# Apple M5 Max 128 GB — Wave 2 Batch 2 Owner-Machine Evidence

Owner-machine evidence for 2 new Apple M5 Max 128 GB Metal NAX recipes (`TensorFold @f38491ee` EXL3 V2 + NVFP4 DFlash2 and `mlx-serve 26.12.1` MLX 6-bit):

- `registry/recipes/apple/apple-m5-max-128gb/inkling-2-mini.tensorfold.256k.exl3-dflash2.json`
- `registry/recipes/apple/apple-m5-max-128gb/lfm2.5-24b-a2b.mlx-serve.128k.6bit-26121.json`

Both qualification proofs were run end-to-end on the same Mac (`Mac17,6`, Apple M5 Max 18-core CPU / 40-core GPU, 128 GB unified memory, macOS 27.2.1 `26B131`) on AC power with Low Power Mode off and default macOS GPU wired memory cap (`iogpu.wired_limit_mb=0`), using `lab/lab.py try --on endpoint` (`f57651e9`, identical to `main`).

## Compliance & Telemetry Summary

- [`host.json`](host.json) — sanitized machine facts (macOS stand-in for Linux `probe.py`)
- `lab/runs/apple-m5-max-128gb.*.json` — byte-identical 6-gate qualification transcripts hashing directly to `proof[0].log`
- `evidence/<run>/memwatch.jsonl` — 1 Hz macOS `vm_stat`, swap, server RSS, and free-disk telemetry (`0` OS swapouts across both runs)
- `evidence/<run>/server.log`, `lab.log`, and `needle.json` — sanitized launch/gate logs and 80%-depth `kit_needle` passes (`229,843` tokens on Inkling-2-Mini 256K; `109,560` tokens on LFM2.5-24B 128K)

| Recipe | `proof.log` | Decode (tok/s) | Prefill (tok/s) | Context tokens | `kit_needle` (80% depth) | Wired (`start -> peak`) | Peak RSS | `dSwapout` | Samples |
| --- | --- | ---: | ---: | ---: | :--- | --- | ---: | ---: | ---: |
| `inkling-2-mini.tensorfold.256k.exl3-dflash2.json` | `sha256:1ae935fe745ddbbd` | **105.7** | **1,493** | 184,730 | PASS (`229,843` tok, `174.3s`) | 5.95 -> 30.21 GiB | 9.74 GiB | 0 | 306 |
| `lfm2.5-24b-a2b.mlx-serve.128k.6bit-26121.json` | `sha256:7d15685556ada748` | **164.3** | **3,247** | 91,882 | PASS (`109,560` tok, `24.8s`) | 5.99 -> 28.78 GiB | 18.28 GiB | 0 | 102 |
