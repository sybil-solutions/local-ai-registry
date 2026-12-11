#!/usr/bin/env bash
# The whole measured run, in order: machine state, memory watch, server, the six lab gates.
#
#   tools/run-lab.sh <work dir> <models dir> <rootfs> <launch json> <recipe weights> <model id> <card id>
set -euo pipefail

WORK="$1"; MODELS="$2"; ROOTFS="$3"; LAUNCH="$4"; WEIGHTS="$5"; MODEL="$6"; CARD="$7"
HERE="$(cd "$(dirname "$0")" && pwd)"
# the checkout this source tree lives in: the first parent that holds lab/lab.py
REG="${REG:-$(cd "$HERE" && while [ ! -f lab/lab.py ] && [ "$PWD" != / ]; do cd ..; done; pwd)}"
LAB="$REG/lab/lab.py"
PORT="${PORT:-8080}"
RUNNER="${RUNNER:-docker}"   # docker | container (bubblewrap, no container runtime)

mkdir -p "$WORK"

# the machine before the launch
free -g > "$WORK/free-before.txt"
/opt/rocm/bin/rocm-smi --showproductname --showmeminfo vram --showuse > "$WORK/rocm-smi-before.txt" 2>&1 || true
cat /proc/meminfo | head -5 > "$WORK/meminfo-before.txt"

# the memory watch runs from before the launch until after the gates
"$HERE/memwatch-amd.sh" "$WORK/memwatch.csv" &
MW=$!
trap 'kill $MW 2>/dev/null || true' EXIT

if [ "$RUNNER" = docker ]; then
  newgrp docker -c "$HERE/run-docker.sh $LAUNCH $MODELS $WORK/server.log $PORT"
else
  "$HERE/run-container.sh" "$LAUNCH" "$MODELS" "$ROOTFS" "$WORK/server.log" "$PORT"
fi

set +e
python3 "$LAB" try "$WEIGHTS" \
  --model "$MODEL" --engine "$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' "$LAUNCH")" \
  --card "$CARD" --on endpoint --endpoint "http://127.0.0.1:$PORT" \
  --gpu "AMD Radeon RX 7900 XTX 24GB (owner: Omarchy 4.5.0, kernel 7.2.15-4-omarchy, Mesa RADV 26.2.5 in the image, gfx1100, Vulkan0 pinned)" 2>&1 | tee "$WORK/lab-try.log"
RC=${PIPESTATUS[0]}
set -e

sleep 3
kill $MW 2>/dev/null || true
wait $MW 2>/dev/null || true

# the run record the lab wrote
cp "$(ls -t "$REG/lab/runs/"*.json | head -1)" "$WORK/lab-run.json"

echo "lab exit code: $RC"
exit $RC
