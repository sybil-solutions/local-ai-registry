#!/usr/bin/env bash
# Start llama-server on 127.0.0.1:8090 with the GSQ-RCO IQ3_XXS weights and one n-gram (engram) table.
#   serve.sh LABEL CTX TABLE DEPTH FLAGS
#     TABLE: q8 (ISTA ngram Q8_0) | iq4 (Unsloth engram IQ4_NL)
#     DEPTH: 0 = MTP off, 1..3 = --spec-type draft-mtp --spec-draft-n-max DEPTH
#     FLAGS: old (the v1 launch) | unsloth (adds --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU)
# Writes run/server.pid and logs/server-LABEL.log.
set -u
label=$1 ctx=$2 table=$3 depth=$4 flags=$5
cd "$HOME/lai-work/qwen4-gsq-v2"
M=models/gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
case $table in
  q8) T=models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf ;;
  iq4) T=models/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file ;;
  *) echo "bad table $table" >&2; exit 2 ;;
esac
extra=()
[ "$depth" -gt 0 ] && extra+=(--spec-type draft-mtp --spec-draft-n-max "$depth")
[ "$flags" = unsloth ] && extra+=(--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU)
mkdir -p run
src/dl-b13145/llama-b13145/llama-server -m "$M" --ple "$T" \
  -ngl 99 -c "$ctx" -np 1 -fa on --jinja --host 127.0.0.1 --port 8090 --no-warmup -cram 0 --alias qwen4 \
  ${extra[@]+"${extra[@]}"} > "logs/server-$label.log" 2>&1 &
echo $! > run/server.pid
for _ in $(seq 180); do
  curl -sf http://127.0.0.1:8090/health >/dev/null && { echo "READY $label pid $(cat run/server.pid)"; exit 0; }
  kill -0 "$(cat run/server.pid)" 2>/dev/null || { echo "DIED $label"; tail -20 "logs/server-$label.log"; exit 1; }
  sleep 1
done
echo "TIMEOUT $label"; exit 1
