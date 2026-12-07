#!/bin/bash
# run_real.sh TOKENS FRACTION [MAXTOK] [THINK] - cold realistic long-context run
# against the server on 8082, with a VRAM sampler alongside.
set -u
U=<data>/Ultra
PY=<home>/.local/share/strata/terminal/current/python/bin/python3
OUT=<data>/registry/data/sources/mi50-32gb/qwen4-35b-a3b-ultra-128k
mkdir -p "$OUT"
cd "$OUT" || exit 1
setsid "$U/vram_sample.sh" "vram-real-$1-$2.log" >/dev/null 2>&1 &
SAM=$!
"$PY" "$U/realistic_test.py" "$@" > "real-$1-$2.log" 2>&1
RC=$?
kill "$SAM" 2>/dev/null
wait "$SAM" 2>/dev/null
echo "DONE rc=$RC"
