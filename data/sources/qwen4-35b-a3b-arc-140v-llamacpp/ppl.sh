#!/usr/bin/env bash
# Perplexity of a model on ppl-corpus.txt (512-token chunks), everything on the GPU, under guard.sh.
#   ppl.sh NAME MODEL_DIR MODEL_FILE   (appends the final estimate to ppl.log)
set -uo pipefail; cd "$(dirname "$0")"
n=${1:?name}; d=${2:?dir}; f=${3:?file}
exec 9>/tmp/inference-hillclimb.lock; flock 9
./guard.sh qwen4 "ppl-$n" & g=$!
docker run --rm --name qwen4 --device /dev/dri -v "$d":/models:ro -v "$PWD":/w:ro --entrypoint /app/llama \
  ghcr.io/ggml-org/llama.cpp@sha256:625192eab33973e92002f7c3ac45b6b0887d250f18cba1541664802330087ad9 \
  perplexity -m "/models/$f" -f /w/ppl-corpus.txt -c 512 -b 512 -ngl 999 --fit off -fa on \
  -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on > "ppl-$n.log" 2>&1
wait $g
echo "$(date -Is) $n $(grep -o -E "Final estimate.*" "ppl-$n.log")" | tee -a ppl.log
