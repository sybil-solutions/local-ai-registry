#!/bin/bash
# The recipe kit's tools/memwatch.sh (kit ef9782c) with the same columns, but gpu_used_mib is read from DRM fdinfo
# (drm-total-vram0, each DRM client counted once, every client on the card) because nvidia-smi does not exist on Intel.
# Arithmetic is in awk rather than bc, which is not installed everywhere. Scanning every fdinfo takes a few seconds,
# so samples land every ~4 s rather than every second.
OUT=${1:-memwatch.csv}
echo "t,mem_available_gb,swap_used_gb,gpu_used_mib" > "$OUT"
while true; do
  read -r ma st sf < <(awk '/MemAvailable/{a=$2}/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print a,t,f}' /proc/meminfo)
  g=$(for f in /proc/[0-9]*/fdinfo/*; do awk '/^drm-client-id/{c=$2} /^drm-total-vram0/{v=$2; u=$3} END{if(c!="" && v!="") {m=(u=="KiB")?v/1024:(u=="MiB")?v:v/1048576; print c, m}}' "$f" 2>/dev/null; done | sort -u -k1,1 | awk '{s+=$2} END{printf "%d", s}')
  awk -v t="$(date +%s)" -v a="$ma" -v s="$st" -v f="$sf" -v g="$g" 'BEGIN{printf "%s,%.2f,%.2f,%s\n", t, a/1000000, (s-f)/1000000, g}' >> "$OUT"
  sleep 1
done
