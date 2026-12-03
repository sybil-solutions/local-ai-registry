#!/bin/bash
# The recipe kit's tools/memwatch.sh, with the GPU column read from amdgpu sysfs (the kit reads nvidia-smi only).
# One CSV line per second: unix_s, MemAvailable, SwapUsed, gpu_used_mib, gpu_total_mib. The two memory columns are
# /proc/meminfo's kB divided by 10^6, as in the kit (the column names say gb): multiply by 1.024 for decimal GB.
# DEV= is the card's sysfs device directory (default card1; check /sys/class/drm/card*/device/vendor).
OUT=${1:-memwatch.csv}
DEV=${DEV:-/sys/class/drm/card1/device}
echo "t,mem_available_gb,swap_used_gb,gpu_used_mib,gpu_total_mib" > "$OUT"
while true; do
  read -r ma st sf < <(awk '/MemAvailable/{a=$2}/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print a,t,f}' /proc/meminfo)
  echo "$(date +%s),$(echo "scale=2;$ma/1000000" | bc),$(echo "scale=2;($st-$sf)/1000000" | bc),$(( $(cat $DEV/mem_info_vram_used) / 1048576 )),$(( $(cat $DEV/mem_info_vram_total) / 1048576 ))" >> "$OUT"
  sleep 1
done
