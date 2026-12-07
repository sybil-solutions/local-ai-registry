# A hipBLASLt tuning table for the Qwen4-35B-A3B prefill GEMMs on gfx1100

Why: Strata's prompt path runs its dense GEMMs through hipBLASLt only when a tuning table for the
running library matches the shape; otherwise it falls back to plain hipBLAS. This model's shapes are
2048/8192/512/256/320, not the Flash-Next shapes the shipped `gfx1100-hipblaslt-100500.txt` was tuned
for, so on this machine **every** dense prompt GEMM fell back:

```
prefill gemm: hipBLASLt summary launches=0 fallbacks=656 unique_fallback_shapes=30
prefill gemm: fallback shape dtype=bf16 T=2048 N=2048 K=2048 ldy=2048
...
```

(`fallback-before.txt` has the full list; `STRATA_HIPBLASLT_VERBOSE=1` prints it at engine exit.)

How the table in this folder was made: the shapes the engine reported were fed to the tree's own
tuner (`tune_hipblaslt`, 12 unique dtype/N/K/ldy combinations, T buckets 4096 and 8192):

```
tune_hipblaslt --shapes-file qwen4-shapes.json --tokens 4096,8192 \
  --workspace-mib 32 --tuning-out gfx1100-hipblaslt-100500.txt
```

17 s on the RX 7900 XTX; every candidate is correctness-gated by the tuner (rel-L2 <= 1e-4,
max-abs <= 1e-2, padding canary) against plain hipBLAS before it can become a row. Result: 24 rows,
header `STRATA_HIPBLASLT_TUNING_V1 gfx1100 100500`.

Effect, same binary and library, interleaved A/B (see `../README.md` for the run):

| | prefill 32K | prefill 111.672 T | TTFT at 111.672 T | decode (panel) | needle |
|---|---:|---:|---:|---:|---|
| no matching table (plain hipBLAS, 656 fallbacks) | 4.500-4.800 tok/s | 5.254 tok/s | 21.3 s | 154-158 tok/s | 3/3 |
| this table (0 fallbacks) | 4.690 tok/s | **7.177 tok/s (+36.6 %)** | **15.6 s** | 154 tok/s | 3/3 |

Decode is unaffected: the table only picks a hipBLASLt algorithm for dense prompt GEMMs, and every
candidate is gated for numerical closeness. Still, a table changes the floating-point summation order, so
outputs can differ in the last bits from the plain-hipBLAS path (not bit-identical; answers checked with
the needle, reasoning, tools and a code sample).

Scoping (the reason it lives in the evidence folder rather than the repo): solution IDs are tied to this
hipBLASLt version (1.5.0 = 100500) and to the gfx1100 family, exactly like Strata's shipped tables. A ROCm
update invalidates it and the engine then falls back on its own. Install: put the file in the engine
folder's `tuning/` directory as `gfx1100-hipblaslt-100500.txt`, or point
`STRATA_HIPBLASLT_TUNING=<path>` at it (this launch's config does the latter).
