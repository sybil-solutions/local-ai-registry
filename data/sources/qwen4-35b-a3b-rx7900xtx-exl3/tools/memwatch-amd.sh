#!/bin/bash
# The kit's tools/memwatch.sh with the AMD counter: same columns, but GPU memory comes from the amdgpu sysfs
# counters of the RX 7900 XTX (PCI 0x744c) instead of nvidia-smi, and arithmetic uses awk instead of bc.
OUT=${1:-memwatch.csv}
DEV=$(for c in /sys/class/drm/card[0-9]*; do [ "$(cat $c/device/device 2>/dev/null)" = 0x744c ] && echo $c/device && break; done)
echo "t,mem_available_gb,swap_used_gb,gpu_used_mib,gpu_total_mib" > "$OUT"
while true; do
  awk -v t="$(date +%s)" -v u="$(cat $DEV/mem_info_vram_used)" -v g="$(cat $DEV/mem_info_vram_total)" \
    '/MemAvailable/{a=$2}/SwapTotal/{st=$2}/SwapFree/{sf=$2}END{printf "%s,%.2f,%.2f,%d,%d\n",t,a/1000000,(st-sf)/1000000,u/1048576,g/1048576}' /proc/meminfo >> "$OUT"
  sleep 1
done
