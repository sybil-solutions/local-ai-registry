# Rhyolite — Cyber-Frost-35B NVFP4 on one RTX 5060 Ti 16 GB (sm_120)

Cyber-Frost-35B (Blackfrost-AI's security-tuned derivative of Qwen4-35B-A3B: 35B total, 3B
active experts, 1M native context, vision, MTP) served from the johnlockejrr
`Cyber-Frost-35B-MLfix-v3.1-Basalt` NVFP4 pack (34.4 GB) by the rhyolite engine
([Nilabh-code/rhyolite](https://github.com/Nilabh-code/rhyolite) at a pinned commit, MIT; a
fork of Basalt) at 512K context on one RTX 5060 Ti 16 GB.

The engine keeps NVFP4 experts on the card, the experts that do not fit in VRAM resident in
host RAM (`--resident-budget-gib 9.5`), an int8 KV cache, DFlash-2 speculative decoding, the
protected sampler build, and the vision encoder (`dynamic`).

## Build

`data/sources/rhyolite/Dockerfile` builds the image from the pinned engine commit
(`ee46b69aee5e61c9ad524df8baed8ccd4b69f4ce`), compiled from source for sm_120
(`kit/build.sh --sampler protected`), on pinned CUDA 13.4.3 devel/runtime base images,
with the Python server venv from the pinned `requirements.txt`. Model weights are not
baked into the image: the pack is mounted at `/models`.

## Run

```
docker run --gpus all -p 8080:8080 -v <weights dir>:/models:ro <image> \
  --sampler protected --model /models/Cyber-Frost-35B-MLfix-v3.1.basalt \
  --alias Cyber-Frost-35B --host 0.0.0.0 --port 8080 \
  --max-context 524288 --ram-mode max --vram-reserve-mib 1250
```

Machine: one RTX 5060 Ti 16 GB (driver 620.85, CUDA 13.5, Linux), i5-13400F (10 cores),
31 GB RAM, NVMe. The engine's measured peak host RAM is 15.4 GiB. The weights directory
must be on a local NVMe SSD: the experts not resident in RAM are read from the pack at
runtime.

## Lab evidence

Six-gate lab run on 2026-12-22 on the owner's RTX 5060 Ti 16 GB, against the engine
build of this Dockerfile: load / chat / reasoning / tools / context / speed all pass.
Across runs this build measured 195–205 tok/s decode and 6.3–8.4k tok/s prefill over a
436,803-token prompt (512K context, 65–69 s); the numbers recorded in the recipe proof
are the last run's. The first pass ran inside the container built from this Dockerfile
with the pack mounted at `/models`. Recipe:
`registry/recipes/nvidia/rtx-5060-ti-16gb/cyber-frost-35b.rhyolite.512k.json`.
