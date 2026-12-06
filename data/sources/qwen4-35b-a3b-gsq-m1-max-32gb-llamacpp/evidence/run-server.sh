#!/usr/bin/env bash
# The measured launch for the Apple M1 Max 32 GB (32-core GPU) Qwen4-35B-A3B GSQ-RCO IQ3_XXS evidence, paths in $HOME form.
# Exactly the command of registry/launches/llama.cpp-metal-qwen4-35b-a3b-gsq-rco-iq3-xxs-mtp3-128k-apple-m1-max-32gb.json,
# run from a directory holding llama-b12969/ (the unpacked pinned prebuilt) and models/ (the pinned weights).
# On top, and only on top: caffeinate so the Mac cannot sleep during the gates.
set -u
cd "$HOME/lai-work/qwen4-gsq/run"
exec caffeinate -dimsu llama-b12969/llama-server \
  -m models/Qwen4-35B-A3B-GSQ-RCO-GGUF-07427053/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple models/Qwen4-35B-A3B-GSQ-RCO-GGUF-07427053/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -c 131072 -np 1 -ngl 99 -fa on --cache-ram 0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --jinja --alias qwen4-35b-a3b --host 127.0.0.1 --port 8080
