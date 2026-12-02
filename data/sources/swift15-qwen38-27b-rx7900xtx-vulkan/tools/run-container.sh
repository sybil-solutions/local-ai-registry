#!/usr/bin/env bash
# Start the pinned llama.cpp image exactly as lab.py renders the launch, and wait for /health.
#
#   tools/run-container.sh <launch.json> <models dir> <rootfs> <log file> <port>
#
# The image's own userspace runs on the host kernel through bubblewrap (this machine has
# no usable container runtime: dockerd is not running and the user is not in the docker
# group). The image digest, the entrypoint and every argument come from lab.py's own
# rendering, so the run cannot drift from the published launch.
set -euo pipefail

LAUNCH="$1"; MODELS="$2"; ROOTFS="$3"; LOG="$4"; PORT="${5:-8080}"
shift $(( $# > 5 ? 5 : $# ))
EXTRA=("$@")   # arguments appended last: llama.cpp takes the last occurrence of a flag
HERE="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$(dirname "$LOG")"

mapfile -t ARGS < <(python3 - "$LAUNCH" <<'PY'
import json, sys
print("\n".join(json.load(open(sys.argv[1]))["args"]))
PY
)

mkdir -p "$ROOTFS/models" "$ROOTFS/root/.cache"
CACHE="${LLAMA_IMAGE_CACHE:-$HOME/.cache/llama-image}"
mkdir -p "$CACHE"

bwrap \
  --unshare-user --unshare-pid --unshare-ipc --unshare-uts --unshare-cgroup \
  --ro-bind "$ROOTFS" / \
  --proc /proc \
  --dev /dev \
  --dev-bind /dev/dri /dev/dri \
  --dev-bind /dev/kfd /dev/kfd \
  --tmpfs /tmp \
  --tmpfs /dev/shm \
  --ro-bind /sys /sys \
  --bind "$MODELS" /models \
  --bind "$CACHE" /root/.cache \
  --setenv HOME /root \
  --setenv XDG_CACHE_HOME /root/.cache \
  --setenv PATH /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  --chdir /app \
  -- /app/llama-server "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} >>"$LOG" 2>&1 &

SRV=$!
echo "llama-server pid $SRV, waiting for /health on :$PORT"
for _ in $(seq 1 900); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "ready after ${SECONDS}s"
    exit 0
  fi
  if ! kill -0 "$SRV" 2>/dev/null; then
    echo "the server exited; last lines of $LOG:" >&2
    tail -30 "$LOG" >&2
    exit 1
  fi
  sleep 1
done
echo "timed out waiting for /health" >&2
exit 1
