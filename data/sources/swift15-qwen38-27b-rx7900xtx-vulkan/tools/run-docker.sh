#!/usr/bin/env bash
# Start the pinned image with docker, exactly as lab.py renders the launch.
#
#   tools/run-docker.sh <launch.json> <models dir> <log file> [port] [extra args...]
#
# The image, the entrypoint and every argument come from the launch file, so the run
# cannot drift from the published launch. The card is passed through by its render node
# and its /dev/kfd, on a bridge network, with the launch's shm.
set -euo pipefail

# The socket belongs to the docker group. A session that is not in it (a service, a tool
# started before the group was added) joins the group for this one command instead of
# needing a new login.
dk() {
  if docker info >/dev/null 2>&1; then
    docker "$@"
  else
    newgrp docker -c "docker $*"
  fi
}

LAUNCH="$1"; MODELS="$2"; LOG="$3"; PORT="${4:-8080}"
shift $(( $# > 4 ? 4 : $# ))
EXTRA=("$@")

IMAGE=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["image"])' "$LAUNCH")
ENTRY=$(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d.get("entrypoint") or "")' "$LAUNCH")
SHM=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("shm") or "8g")' "$LAUNCH")
CPORT=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("port") or 8080)' "$LAUNCH")
mapfile -t ARGS < <(python3 -c 'import json,sys;print("\n".join(json.load(open(sys.argv[1]))["args"]))' "$LAUNCH")

RENDER=$(ls -d /dev/dri/renderD* | head -1)
NAME="local-ai-$(basename "$LAUNCH" .json | tr -cd 'a-z0-9-')"

mkdir -p "$(dirname "$LOG")"
dk rm -f "$NAME" >/dev/null 2>&1 || true
dk run -d --name "$NAME" --network bridge --shm-size "$SHM" \
  -p "127.0.0.1:$PORT:$CPORT" \
  --device "$RENDER" --device /dev/kfd \
  -v "$MODELS:/models:ro" \
  ${ENTRY:+--entrypoint "$ENTRY"} \
  "$IMAGE" "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} >>"$LOG" 2>&1

# the container's own log, kept with the run
{
  echo "# docker run $NAME"
  echo "# image $IMAGE"
  echo "# args ${ARGS[*]}"
} > "$LOG"

echo "docker run: $NAME (image $IMAGE)"
for _ in $(seq 1 900); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "ready after ${SECONDS}s"
    # follow the container's log into the file
    dk logs -f "$NAME" >>"$LOG" 2>&1 &
    echo $! > "$LOG.follow"
    exit 0
  fi
  if ! dk inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -q true; then
    echo "the container exited; its log:" >&2
    dk logs "$NAME" | tail -30 >&2
    exit 1
  fi
  sleep 1
done
echo "timed out waiting for /health" >&2
exit 1
