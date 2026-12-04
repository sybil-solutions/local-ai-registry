#!/usr/bin/env bash
# Stops container C when the desktop is at risk (MemAvailable + GPUReclaim < MIN_GIB, or memory PSI full avg10 > MAX_PSI below 1.5 × MIN_GIB) and
# samples meminfo to memlog.csv. Exits when C has been seen and is gone again, or after 120 s without seeing it.
#   guard.sh C NAME [MIN_GIB=4] [MAX_PSI=5]
c=${1:?container}; name=${2:?run name}; min=$(( ${3:-4} * 1048576 )); maxpsi=${4:-5}; seen=0; t0=$(date +%s)
while :; do
  if docker inspect "$c" >/dev/null 2>&1; then seen=1
  elif [ $seen = 1 ] || [ $(( $(date +%s) - t0 )) -gt 120 ]; then exit 0; fi
  read -r avail gpu cached < <(awk '/^MemAvailable/{a+=$2}/^GPUReclaim/{a+=$2}/^GPUActive/{g=$2}/^Cached/{c=$2}END{print a,g,c}' /proc/meminfo)
  psi=$(awk '/^full/{split($2,a,"="); print a[2]}' /proc/pressure/memory)
  echo "$(date +%s),$name,$avail,$gpu,$cached,$psi" >> memlog.csv
  if [ $seen = 1 ] && { [ "$avail" -lt "$min" ] || { [ "$avail" -lt $((3 * min / 2)) ] && awk -v p="$psi" -v m="$maxpsi" 'BEGIN{exit !(p>m)}'; }; }; then
    echo "$(date -Is) GUARD $name: MemAvailable=$((avail/1024)) MiB psi_full=$psi -> stopping $c" | tee -a guard.log
    docker stop -t 10 "$c" >/dev/null 2>&1; exit 1
  fi
  sleep 1
done
