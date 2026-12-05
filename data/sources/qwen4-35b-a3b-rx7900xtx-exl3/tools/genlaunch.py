#!/usr/bin/env python3
"""Generate the two Qwen4 EXL3 RX 7900 XTX launches. genlaunch.py [notes.json]  (notes: per-ctx about/needs numbers)"""
import json, sys
from pathlib import Path
REG = Path(__file__).resolve().parent.parent / "registry/registry/launches"
TABBY = "5a9afb1620734c22aeb46af86cdd6642ea7fa970"; EXL = "56e52987512477e61531ea52b9faaf2b885b0f8f"
REV = "4e07bf6fa3dcf1a1d9cd6d7c0a05e37854e2e493"; MD = "Qwen4-35B-A3B-exl3-3.65bpw"
notes = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else {}
SETUP = ("Not Docker; Linux on an RX 7900 XTX (gfx1100), host amdgpu driver, git and uv only; no system ROCm. "
 "ExLlamaV3 v1.7.0 (the first release with Qwen4) is built from its release commit for gfx1100 (the prebuilt ROCm wheels have "
 "faulted on model load on this card in earlier releases, the source build runs). Steps, run once (the build takes about 15 min on 16 threads): "
 f"git clone https://github.com/theroyallab/tabbyAPI && cd tabbyAPI && git checkout {TABBY}; uv venv -p 3.12 venv; export VIRTUAL_ENV=$PWD/venv; "
 "IDX='--index-strategy unsafe-best-match --extra-index-url https://stable.repo.amd.com/rocm/pytorch/whl-next/ --extra-index-url https://stable.repo.amd.com/rocm/core/whl-next/'; "
 "uv pip install $IDX torch==2.13.0+rocm10.0.0 'rocm[libraries,devel]==10.0.0' amd-torch-device-gfx1100==2.13.0+rocm10.0.0 setuptools==84.0.0 wheel packaging ninja numpy safetensors tokenizers; "
 "venv/bin/python -m rocm_sdk init; "
 f"PYTORCH_ROCM_ARCH=gfx1100 uv pip install $IDX --no-build-isolation 'exllamav3 @ git+https://github.com/turboderp-org/exllamav3@{EXL}'; "
 "uv pip install --no-deps .; then TabbyAPI's own dependencies without its CUDA wheels: uv pip install 'fastapi-slim>=0.115' 'pydantic>=2.11,<3' ruamel.yaml rich 'uvicorn>=0.28.1' 'jinja2>=3.1.0' loguru 'sse-starlette>=2.2.0' aiofiles aiohttp async_lru huggingface_hub psutil 'httptools>=0.5.0' pillow requests uvloop. "
 f"Download the 3.65bpw_h5_ng8 branch of turboderp/Qwen4-35B-A3B-exl3 at the pinned revision to models/{MD} (38.8 GB: 17.9 GB of GPU weights plus the 20.8 GB n-gram table) on a local NVMe SSD and write this config to config.yml. "
 "The n-gram table is not loaded: ExLlamaV3 streams the rows each token needs from disk (the page cache keeps the hot rows), so the weights must be on an NVMe SSD. "
 "The MTP head and vision encoder ship inside the quant; no separate draft model. TabbyAPI 5a9afb1 parses Qwen4 tool calls with tool_format qwen3_coder and splits <think> reasoning. "
 "HIP_VISIBLE_DEVICES hides a Ryzen iGPU. PYTORCH_HIP_ALLOC_CONF=expandable_segments:True stops the caching allocator from fragmenting on long prefills: without it a 100K-200K prompt of varied text left the server ~2.5 GB larger and the whole card at 23.9-24.3 of 24 GB; with it the same prompts peak ~1.2 GB above the loaded size at the same speed. The first requests after a fresh install compile Triton kernels for each new prompt shape (a cold prompt can take ~15 s once); the cache persists in ~/.triton.")
def gen(ctx, cache):
    k = ctx // 1024; kb = cache.split(",")[0]; kvtag = "" if cache == "8,8" else f"-kv{kb}"
    lid = f"exllamav3-rocm-qwen4-35b-a3b-exl3-3.65bpw-mtp2{kvtag}-vision-{k}k-rx-7900-xtx-24gb"
    cfg = f"""# Qwen4-35B-A3B EXL3 3.65 bpw on one RX 7900 XTX (24 GB): {k}K context, {kb}-bit KV cache, MTP draft 2, vision
network:
  host: 127.0.0.1
  port: 5000
  disable_auth: true
  allowed_origins: []
logging:
  log_prompt: false
  log_requests: false
model:
  model_dir: models
  model_name: {MD}
  backend: exllamav3
  max_seq_len: {ctx}
  cache_size: {ctx}
  cache_mode: {cache}
  max_batch_size: 1
  chunk_size: 4096
  vision: true
  vision_offload: false
  reasoning: true
  tool_format: qwen3_coder
draft_model:
  draft_mode: mtp
  draft_cache_mode: {cache}
  draft_num_tokens: 2
"""
    n = notes.get(str(k), {})
    about = (f"Qwen4-35B-A3B EXL3 3.65 bpw (turboderp's self-calibrated 3.65bpw_h5_ng8 quant) with its built-in MTP head drafting 2 tokens, "
             f"{kb}-bit KV cache and GPU vision on one RX 7900 XTX at {k}K: unpatched TabbyAPI 5a9afb1 on ExLlamaV3 v1.7.0 (56e5298) built from source "
             f"for ROCm 10, gfx1100; the 20.8 GB n-gram table is streamed from disk. " + n.get("about", ""))
    d = {"id": lid, "kind": "host", "engine": "exllamav3", "about": about.strip(),
         "command": ["venv/bin/python", "main.py", "--config", "config.yml"],
         "install": f"https://github.com/theroyallab/tabbyAPI/tree/{TABBY}", "env": {"HIP_VISIBLE_DEVICES": "0", "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"}, "port": 5000,
         "weights": [{"repo": "turboderp/Qwen4-35B-A3B-exl3", "revision": REV, "at": f"models/{MD}", "layout": "dir"}],
         "config": {"at": "config.yml", "text": cfg}, "ctx": ctx, "seqs": 1, "vision": True, "backend": "amd-rocm",
         "needs": {"host_ram_gb": n.get("host_ram_gb", 4), "disk_gb": 38.8, "fast_storage": "nvme"},
         "setup": SETUP, "source": f"https://github.com/turboderp-org/exllamav3/tree/{EXL}"}
    (REG / f"{lid}.json").write_text(json.dumps(d, indent=1) + "\n")
    print(lid)
gen(131072, "8,8"); gen(262144, "4,4")
