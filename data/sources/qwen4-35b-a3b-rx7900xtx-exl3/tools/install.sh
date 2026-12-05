#!/bin/bash
# Clean install exactly as the launch's setup text says (TabbyAPI 5a9afb1 + ExLlamaV3 v1.7.0 56e52987 from source, gfx1100)
set -e
cd "$(dirname "$0")"
git clone -q https://github.com/theroyallab/tabbyAPI && cd tabbyAPI && git checkout -q 5a9afb1620734c22aeb46af86cdd6642ea7fa970
uv venv -q -p 3.12 venv; export VIRTUAL_ENV=$PWD/venv
IDX='--index-strategy unsafe-best-match --extra-index-url https://stable.repo.amd.com/rocm/pytorch/whl-next/ --extra-index-url https://stable.repo.amd.com/rocm/core/whl-next/'
uv pip install $IDX torch==2.13.0+rocm10.0.0 'rocm[libraries,devel]==10.0.0' amd-torch-device-gfx1100==2.13.0+rocm10.0.0 setuptools==84.0.0 wheel packaging ninja numpy safetensors tokenizers
venv/bin/python -m rocm_sdk init
PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS=12 uv pip install $IDX --no-build-isolation 'exllamav3 @ git+https://github.com/turboderp-org/exllamav3@56e52987512477e61531ea52b9faaf2b885b0f8f'
uv pip install --no-deps .
uv pip install 'fastapi-slim>=0.115' 'pydantic>=2.11,<3' ruamel.yaml rich 'uvicorn>=0.28.1' 'jinja2>=3.1.0' loguru 'sse-starlette>=2.2.0' aiofiles aiohttp async_lru huggingface_hub psutil 'httptools>=0.5.0' pillow requests uvloop
echo INSTALL_OK
