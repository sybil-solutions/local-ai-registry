#!/usr/bin/env bash
# Run benchmark legs one after another. Each argument is one leg:
#   "LABEL CTX TABLE DEPTH FLAGS LENGTHS REPS"
# For each leg: start the server (serve.sh), run leg.sh, stop the server, wait 15 s.
set -u
cd "$HOME/lai-work/qwen4-gsq-v2"
for spec in "$@"; do
  read -r label ctx table depth flags lengths reps <<< "$spec"
  echo "=== $(date -u +%H:%M:%S) $label"
  if harness/serve.sh "$label" "$ctx" "$table" "$depth" "$flags"; then
    harness/leg.sh "$label" "$lengths" "$reps" > "logs/leg-$label.out" 2>&1
    tail -12 "logs/leg-$label.out"
  fi
  kill "$(cat run/server.pid)" 2>/dev/null
  while kill -0 "$(cat run/server.pid)" 2>/dev/null; do sleep 1; done
  sleep 15
done
echo MATRIX_DONE
