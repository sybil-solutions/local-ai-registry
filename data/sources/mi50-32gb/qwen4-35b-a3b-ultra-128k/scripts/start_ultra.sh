#!/bin/bash
# start_ultra.sh - start the final Qwen4-35B-A3B-Ultra 128K server on port 8082.
#
#   bash start_ultra.sh          # profile: strata-qwen4-35b-a3b-ultra-128k.json
#   bash start_ultra.sh -f       # same, foreground (Ctrl-C stops it)
#
# The profile is the winner of the A/B in the registry attempt dir:
#   Qwen4-35B-A3B-Ultra.strata + PLE-Q8_0 + MTP (spec 2), KV int8,
#   --max-ctx 131072, STRATA_Q4_GRAPH=1, GPU 1 (MI50/gfx906), port 8082.
# Idle VRAM is ~31.6 GiB of 31.98 GiB, so only ONE strata instance may run.
# Stop it with ../Ultra/stop_ultra.sh or stop it in the foreground.
set -euo pipefail
PROFILE=<home>/.local/share/strata/install/strata-qwen4-35b-a3b-ultra-128k.json
PORT=${PORT:-8082}

if [ "${1:-}" = "-f" ]; then
  exec <home>/.local/bin/strata serve --profile "$PROFILE" --port "$PORT"
fi
exec "$(dirname "$0")/start_profile.sh" "$PROFILE" <data>/logs/ultra-128k.log
