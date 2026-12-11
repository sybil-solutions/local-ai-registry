#!/usr/bin/env bash
# Start llama-server on 127.0.0.1:8090 with IQ3_XXS and the Q8_0 n-gram table (memory-mapped, the default).
#   serve.sh LABEL CTX [mtp]
set -u
label=$1 ctx=$2 mode=${3:-ar}
cd "$HOME/lai-work/qwen4-gsq"
M=models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
spec=()
[ "$mode" = mtp ] && spec=(--spec-type draft-mtp --spec-draft-n-max 3)
exec src/llama.cpp/build/bin/llama-server -m "$M" --ple models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  -ngl 99 -c "$ctx" -np 1 -fa on --jinja --host 127.0.0.1 --port 8090 --no-warmup -cram 0 \
  ${spec[@]+"${spec[@]}"} > "logs/server-$label.log" 2>&1
