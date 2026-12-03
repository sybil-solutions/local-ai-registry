#!/usr/bin/env bash
# Host + GPU memory while the server starts and serves (AMD: rocm-smi / amdgpu residency).
#   memwatch-amd.sh <csv>
set -u
OUT="${1:-memwatch.csv}"
# the card with the most VRAM (the iGPU is a second, tiny drm node)
DEV=""
BEST=0
for d in /sys/class/drm/card*/device; do
  t=$(cat "$d/mem_info_vram_total" 2>/dev/null || echo 0)
  if [ "$t" -gt "$BEST" ]; then BEST=$t; DEV="$d"; fi
done
echo "t,mem_available_gb,swap_used_gb,vram_used_mib,vram_total_mib" > "$OUT"
while true; do
  read -r ma st sf < <(awk '/MemAvailable/{a=$2}/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print a,t,f}' /proc/meminfo)
  vram=$(( $(cat "$DEV/mem_info_vram_used" 2>/dev/null || echo 0) / 1048576 ))
  total=$(( $(cat "$DEV/mem_info_vram_total" 2>/dev/null || echo 0) / 1048576 ))
  awk -v t="$(date +%s)" -v ma="$ma" -v sw="$((st - sf))" -v v="$vram" -v tot="$total" \
    'BEGIN {printf "%d,%.2f,%.2f,%d,%d\n", t, ma/1000000, sw/1000000, v, tot}' >> "$OUT"
  sleep 1
done
