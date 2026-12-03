#!/bin/bash
# Start the registry launch exactly as rendered by lab.py: same image digest, args, shm, weights mount,
# with only the RX 9070 XT's render node passed in (PCI= picks it; see ls /dev/dri/by-path). Serves on 127.0.0.1:18080.
# Usage: MODELS=<dir with the GGUFs> run-container.sh <launch-id>   (stop: podman rm -f inkling-9070-lab)
set -euo pipefail
REG=${REG:-$(git rev-parse --show-toplevel)}   # this registry checkout
MODELS=${MODELS:?set MODELS to the directory holding the GGUFs the launch lists}
ID=$1
L=$(python3 "$REG/lab/lab.py" try ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF@f0da1097633dd7c2f5733e4077cff861be122245 \
    --model inkling-2-mini --engine "$ID" --card rx-9070-xt-16gb --dry-run)
IMAGE=$(jq -r .launch.image <<<"$L"); SHM=$(jq -r .launch.shm <<<"$L")
mapfile -t ARGS < <(jq -r '.launch.args[]' <<<"$L")
NODE=$(readlink -f /dev/dri/by-path/${PCI:-pci-0000:03:00.0}-render)
podman rm -f inkling-9070-lab >/dev/null 2>&1 || true
# Real files, not the lab dir's symlinks: the container cannot follow links outside the mount.
exec podman run -d --name inkling-9070-lab --security-opt no-new-privileges --device "$NODE" --group-add keep-groups \
  --shm-size "$SHM" -p 127.0.0.1:18080:8080 -v "$MODELS:/models:ro,Z" \
  "$IMAGE" "${ARGS[@]}"
