#!/usr/bin/env bash
# Runs configs through the serialized queue, each under guard.sh, refusing to start with MemAvailable + GPUReclaim < NEED_GIB (default 14).
#   run.sh NAME...   (from this directory)
cd "$(dirname "$0")"
for n in "$@"; do
  avail=$(awk '/^(MemAvailable|GPUReclaim):/{s+=$2} END{print int(s/1048576)}' /proc/meminfo)
  if [ "$avail" -lt "${NEED_GIB:-14}" ]; then echo "$(date -Is) $n SKIPPED: ${avail} GiB available" | tee -a guard.log; continue; fi
  awk '/^GPUActive/{print $2}' /proc/meminfo > gpu_base.kb
  echo "$(date -Is) $n profile=$(powerprofilesctl get) ac=$(cat /sys/class/power_supply/AC*/online) avail=${avail}G gpu_base=$(cat gpu_base.kb)kB" >> profile.log
  ./guard.sh qwen4 "$n" & g=$!
  bash ../../../.claude/skills/inference-optimisation/scripts/queue.sh "$n"
  docker stop -t 30 qwen4 >/dev/null 2>&1; wait $g
done
