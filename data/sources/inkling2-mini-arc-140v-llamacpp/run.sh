#!/usr/bin/env bash
# Runs the given configs through the serialized queue while sampling GPU clock and throttle reasons.
#   run.sh NAME...   (from this directory)
cd "$(dirname "$0")"
F=/sys/class/drm/card0/device/tile0/gt0/freq0
( while :; do echo "$(date +%s.%N | cut -c1-14),$(cat $F/act_freq),$(cat $F/throttle/reasons 2>/dev/null | tr ' ' '|')"; sleep 0.5; done ) >> "${FREQ_LOG:-gpufreq.csv}" &
S=$!
for n in "$@"; do
  echo "$(date -Is) $n profile=$(powerprofilesctl get) ac=$(cat /sys/class/power_supply/AC*/online)" >> profile.log
  bash ../../../.claude/skills/inference-optimisation/scripts/queue.sh "$n"
  echo "$(date -Is) $n end profile=$(powerprofilesctl get)" >> profile.log
done
kill $S
