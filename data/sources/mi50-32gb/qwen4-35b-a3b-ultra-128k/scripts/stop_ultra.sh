#!/bin/bash
# stop_ultra.sh - stop the Strata Ultra server started by serve_ultra.sh.
#
# Order matters: the control plane is killed FIRST (it owns the engine and
# restarts it if the engine dies), then the engine.  Killing the engine first
# can leave a freshly restarted orphan holding the MI50.
set -uo pipefail
PORT=8082
CTRL=$(pgrep -f 'strata.py serve --profile .*strata-qwen4-35b-a3b-ultra' | head -1)
SERVE=$(pgrep -f 'strata-q4-lite --serve' | head -1)
echo "CTRL=${CTRL:-none} SERVE=${SERVE:-none}"

if [ -n "$CTRL" ]; then kill -TERM "$CTRL" 2>/dev/null && echo "TERM ctrl $CTRL"; fi
for i in $(seq 1 20); do
  curl -sf -m 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || break
  sleep 1
done
sleep 1
if [ -n "$CTRL" ] && kill -0 "$CTRL" 2>/dev/null; then kill -KILL "$CTRL" 2>/dev/null && echo "KILL ctrl $CTRL"; fi

for p in $(pgrep -f 'strata-q4-lite --serve'); do
  kill -TERM "$p" 2>/dev/null && echo "TERM engine $p"
done
for i in $(seq 1 10); do
  pgrep -f 'strata-q4-lite --serve' >/dev/null 2>&1 || break
  sleep 1
done
for p in $(pgrep -f 'strata-q4-lite --serve'); do
  kill -KILL "$p" 2>/dev/null && echo "KILL engine $p"
done
sleep 1
if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "WARNUNG: port ${PORT} antwortet noch" >&2
else
  echo "gestoppt, port ${PORT} frei"
fi
