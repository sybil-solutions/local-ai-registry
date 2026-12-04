#!/usr/bin/env bash
set -euo pipefail
exec "$HOME/Projects/localAI/qwen4-m1-tuning/llama-b12977/llama-server" \
  -m "$HOME/models/Qwen4-35B-A3B-GGUF-13973011/Qwen4-35B-A3B-Q4_K_M.gguf" \
  --jinja -ngl 99 -fa on --fit off \
  -c 131072 -np 1 -b 2048 -ub 512 \
  -ctk q8_0 -ctv q8_0 --poll 0 --cache-ram 0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --no-ui --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 8080
