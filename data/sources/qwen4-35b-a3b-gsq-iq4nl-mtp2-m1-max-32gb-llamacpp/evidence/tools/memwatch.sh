#!/usr/bin/env bash
# 1 Hz memory log for macOS, as in the Osaurus test, but for llama-server.
# Each line: UTC time, system wired+active+compressed GiB, swap used MiB, system Pageins counter,
# llama-server physical footprint GiB (includes Metal buffers).
#   memwatch.sh OUT.jsonl
set -u
out=$1
while :; do
  read -r sys pageins < <(vm_stat | awk '/page size of/ {ps=$8} /Pages active/ {a=$3} /Pages wired down/ {w=$4}
    /occupied by compressor/ {c=$5} /^Pageins/ {p=$2}
    END {gsub(/\./,"",a); gsub(/\./,"",w); gsub(/\./,"",c); gsub(/\./,"",p); printf "%.2f %s", (a+w+c)*ps/2^30, p}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub(/M/,"",$6); print $6}')
  pid=$(cat "$HOME/lai-work/qwen4-gsq-v2/run/server.pid")
  fp=$(footprint -f bytes -p "$pid" 2>/dev/null | awk '/Footprint:/ {for (i=1;i<=NF;i++) if ($i=="Footprint:") {printf "%.2f", $(i+1)/2^30; exit}}')
  printf '{"t":"%s","sys_gib":%s,"swap_used_mib":%s,"sys_pageins":%s,"server_footprint_gib":%s}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$sys" "${swap:-0}" "${pageins:-0}" "${fp:-0}" >> "$out"
  sleep 1
done
