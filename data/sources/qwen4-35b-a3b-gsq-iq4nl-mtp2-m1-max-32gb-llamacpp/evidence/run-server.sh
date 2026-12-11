#!/usr/bin/env bash
# The exact command of registry/launches/llama.cpp-metal-qwen4-35b-a3b-gsq-rco-iq3-xxs-iq4nl-engram-mtp2-128k-apple-m1-max-32gb.json,
# run from a directory holding llama-b13145/ and models/. On top, and only on top: caffeinate.
set -u
cd "$HOME/lai-work/qwen4-gsq-v2/labrun"
exec caffeinate -dimsu llama-b13145/llama-server \
  -m models/Qwen4-35B-A3B-GSQ-RCO-GGUF-07427053/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple models/Qwen4-35B-A3B-GGUF-3260a77d/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  -c 131072 -np 1 -ngl 99 -fa on --cache-ram 0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --jinja --alias qwen4-35b-a3b --host 127.0.0.1 --port 8080
