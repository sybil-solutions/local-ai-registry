# Inkling-2-Mini on Intel Arc B580 12 GB (ArcAngel)

`unsloth/Inkling-2-Mini-GGUF` UD-Q2_K_XL (9.14 GB) served by [ArcAngel](https://github.com/itstxl/arcangel), a SYCL
engine written for Inkling 2 Mini on Xe2. The whole model is on the card, with a 131,072-token context, a 4-bit KV
cache and one slot. Speculative decoding uses copy drafting first, then the DFlash2 drafter
(`incoai/Inkling-2-Mini-DFlash2`).

Image: `ghcr.io/itstxl/arcangel@sha256:4910c30d5083ce725ab4020eb53f08c7cd7ae1262ca989df36db0da0d5511ca5`. It is built
from [`a3a0394`](https://github.com/itstxl/arcangel/tree/a3a03947f3e144aea77a810bb123ceba5f4288cc) by
[`release-image.yml`](https://github.com/itstxl/arcangel/actions/runs/46304209392) on GitHub-hosted runners, with a
build attestation:

```bash
gh attestation verify oci://ghcr.io/itstxl/arcangel@sha256:4910c30d5083ce725ab4020eb53f08c7cd7ae1262ca989df36db0da0d5511ca5 \
  --repo itstxl/arcangel --deny-self-hosted-runners \
  --cert-identity-regex '^https://github.com/itstxl/arcangel/\.github/workflows/release-image\.yml@refs/heads/main$'
```

Its kernels are compiled ahead of time for `bmg_g21`, `bmg_g31` and `lnl_m`, so a start needs no kernel JIT. Once the
weights are in the page cache it is ready about 3 s after the container starts.

## Lab runs

Both runs used `lab.py try --on endpoint` against the container on the machine in [`evidence/host.txt`](evidence/host.txt),
with the launch exactly as `registry/launches/arcangel-inkling-2-mini-ud-q2-k-xl-dflash2-128k-intel-arc-b580-12gb.json`
states it (launch sha256 `1bb99719…`).

| run | gates | decode tok/s | prefill tok/s | context gate |
|---|---|---|---|---|
| [`20261129T214611`](evidence/) | all six | 66.6 | 568 | 91,890 prompt tokens, code recalled |
| [`20261129T215041`](evidence/) | all six | 67.0 | 563 | 91,890 prompt tokens, code recalled |

## Memory

[`evidence/memwatch.csv`](evidence/memwatch.csv) covers the second run, from before the container started until after
the last gate. The kit's `tools/memwatch.sh` reads GPU memory only through `nvidia-smi`, so it was recorded with
[`memwatch-xe.sh`](memwatch-xe.sh). That script keeps the same columns but reads `gpu_used_mib` from DRM fdinfo
(`drm-total-vram0`, each client counted once, every client on the card). Scanning fdinfo takes a few seconds, so
samples land about every 4 s.

| | |
|---|---|
| card memory in use before the container (desktop on the same card) | 605 MiB |
| card memory peak, all clients | 12,223 of 12,288 MiB |
| ArcAngel's own share at the peak | about 11,618 MiB (11.3 GiB) |
| host RAM drop | 2.1 GB |
| swap | unchanged |

ArcAngel plans its memory at startup against the card's free memory. With a heavier desktop on the same card it
refuses to start; it never spills into system RAM. At 131,072 context on the B580 it used a 512-token prompt chunk
(1,024 at 98,304).

## Not from the recipe kit

The kit has one target (`qwen3.8-flash-next-offload`), its reference panel scores that model only, and `tools/sweep.py`
drives SGLang's native `/generate`, which ArcAngel does not serve. So there is no kit submission file. The lab proof,
the memory log and the host description above stand in for it.
