#!/usr/bin/env bash
# One benchmark leg against the running llama-server: memwatch + rusage snapshots around ctxbench.
#   leg.sh LABEL LENGTHS REPS
# Writes results/LABEL.jsonl, LABEL.memwatch.jsonl, LABEL.rusage.jsonl (before/after; pageins and n-gram resident size).
set -u
label=$1 lengths=$2 reps=$3
cd "$HOME/lai-work/qwen4-gsq"
H=harness
pid=$(pgrep -x llama-server | head -1)
python3 -I $H/rusage.py "$pid" | sed 's/^{/{"at":"before",/' >> "results/$label.rusage.jsonl"
"$H/memwatch.sh" "results/$label.memwatch.jsonl" & mw=$!
trap 'kill $mw 2>/dev/null' EXIT
python3 -I "$H/ctxbench.py" "$label" http://127.0.0.1:8090 qwen4 "results/$label.jsonl" \
  --reps "$reps" --max-tokens 512 --lengths "$lengths"
python3 -I $H/rusage.py "$pid" | sed 's/^{/{"at":"after",/' >> "results/$label.rusage.jsonl"
sleep 2
echo LEG_DONE
