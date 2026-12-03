#!/usr/bin/env bash
# The device memory each configuration holds, measured on its own: wait for the card to be
# quiet, start the server from the launch, read the card's VRAM once the model is loaded,
# stop it.
#
#   tools/vram-matrix.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../../../../.." && pwd)"
export MODELS="$WS/models"
export ROOTFS="$WS/image/rootfs"
OUT="$HERE/bench-launches"
NAME=local-ai-llamacpp-vulkan-swift-15-qwen38-27b-iq3-s-mtp-128k-rx-7900-xtx

DEV=$(for d in /sys/class/drm/card*/device; do
  t=$(cat "$d/mem_info_vram_total" 2>/dev/null || echo 0); echo "$t $d"; done | sort -rn | head -1 | cut -d' ' -f2)

mib() { echo $(( $(cat "$1" 2>/dev/null || echo 0) / 1048576 )); }

quiet() {  # wait until the card is free again (the driver frees in steps)
  for _ in $(seq 1 90); do
    [ "$(mib "$DEV/mem_info_vram_used")" -lt 2048 ] && return 0
    sleep 2
  done
}

vram() {  # vram <launch file> <label>
  local launch="$1" label="$2"
  newgrp docker -c "docker rm -f \$(docker ps -aq)" >/dev/null 2>&1
  quiet
  local idle before after
  idle=$(mib "$DEV/mem_info_vram_used")
  LAUNCH="$launch" MODELS="$MODELS" ROOTFS="$ROOTFS" RUNNER=docker PORT=8099 \
    "$HERE/run-docker.sh" "$launch" "$MODELS" "$HERE/logs/vram-$(echo "$label" | tr -cd 'a-z0-9').log" 8099 >/dev/null 2>&1
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:8099/health" >/dev/null 2>&1 && break
    sleep 1
  done
  sleep 10
  after=$(mib "$DEV/mem_info_vram_used")
  echo "$label: server $(( after - idle )) MiB, card $after MiB of $(mib "$DEV/mem_info_vram_total") MiB"
  newgrp docker -c "docker rm -f \$(docker ps -aq)" >/dev/null 2>&1
  sleep 4
}

vram "$WS/local-ai-registry/registry/launches/llama.cpp-vulkan-swift-1.5-qwen3.8-27b-iq3-s-mtp-128k-rx-7900-xtx.json" "base q5_0/q4_1"
vram "$OUT/kv-q8.json" "kv-q8 q8_0/q8_0"
vram "$WS/local-ai-registry/registry/launches/llama.cpp-vulkan-swift-1.5-qwen3.8-27b-iq3-s-mtp-256k-rx-7900-xtx.json" "256k q5_0/q4_1"
