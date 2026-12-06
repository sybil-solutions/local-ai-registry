#!/bin/bash
# start_profile.sh PROFILE.json [LOG] - start a Strata profile on port 8082
# (the endpoint DSH's strata-local provider uses) and wait for /health.
#
#   bash start_profile.sh <home>/.local/share/strata/install/strata-qwen4-35b-a3b-ultra-128k-int8.json
set -uo pipefail
CFG=${1:?usage: start_profile.sh PROFILE.json [LOG]}
PORT=${PORT:-8082}
LOG=${2:-<data>/logs/ultra-$(basename "$CFG" .json | sed 's/^strata-qwen4-35b-a3b-ultra-//').log}

if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "ABBRUCH: already running on ${PORT}:" >&2
  curl -s -m 3 "http://127.0.0.1:${PORT}/health" >&2; echo >&2
  exit 1
fi
if pgrep -f 'strata-q4-lite --serve' >/dev/null 2>&1 || pgrep -f 'strata.py serve' >/dev/null 2>&1; then
  echo "ABBRUCH: another strata instance is running (VRAM)." >&2
  pgrep -af 'strata' >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG")"
: > "$LOG"
cd <data> || exit 1
nohup <home>/.local/bin/strata serve --profile "$CFG" --port "$PORT" >> "$LOG" 2>&1 &
echo "started control-plane pid $!, profile $(basename "$CFG"), log $LOG"
for i in $(seq 1 150); do
  if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "HEALTH_OK after $((i*2))s"
    curl -s -m 3 "http://127.0.0.1:${PORT}/health"; echo
    exit 0
  fi
  sleep 2
done
echo "TIMEOUT waiting for /health - see $LOG" >&2
tail -40 "$LOG" >&2
exit 1
