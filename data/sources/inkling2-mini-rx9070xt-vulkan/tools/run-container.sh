#!/bin/bash
# Start the registry launch exactly as rendered by lab.py: same image digest, args, env, shm and weights mount, with
# the devices app/core/local-ai passes for an amd-rocm card: /dev/kfd and every AMD render node, not only the card's.
# Serves on 127.0.0.1:18080.
# Usage: MODELS=<dir with the GGUFs the launch lists> run-container.sh <launch-id>   (stop: podman rm -f inkling-9070-lab)
set -euo pipefail
REG=${REG:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}   # this registry checkout
MODELS=${MODELS:?set MODELS to the directory holding the GGUFs the launch lists}
ID=$1
L=$(python3 "$REG/lab/lab.py" try ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF@f0da1097633dd7c2f5733e4077cff861be122245 \
    --model inkling-2-mini --engine "$ID" --card rx-9070-xt-16gb --dry-run)
IMAGE=$(jq -r .launch.image <<<"$L"); SHM=$(jq -r .launch.shm <<<"$L")
mapfile -t ARGS < <(jq -r '.launch.args[]' <<<"$L")
ENV=(); while IFS= read -r kv; do ENV+=(--env "$kv"); done < <(jq -r '.launch.env // {} | to_entries[] | "\(.key)=\(.value)"' <<<"$L")
DEVS=(--device /dev/kfd)
for n in /sys/class/drm/renderD*; do
  [[ $(cat "$n/device/vendor") == 0x1002 ]] && DEVS+=(--device "/dev/dri/${n##*/}")
done
podman rm -f inkling-9070-lab >/dev/null 2>&1 || true
# Real files, not the lab dir's symlinks: the container cannot follow links outside the mount.
exec podman run -d --name inkling-9070-lab --security-opt no-new-privileges "${DEVS[@]}" --group-add keep-groups \
  "${ENV[@]}" --shm-size "$SHM" -p 127.0.0.1:18080:8080 -v "$MODELS:/models:ro,Z" \
  "$IMAGE" "${ARGS[@]}"
