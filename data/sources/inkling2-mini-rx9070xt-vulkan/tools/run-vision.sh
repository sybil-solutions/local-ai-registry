#!/bin/bash
# One owner run of the vision launch: snapshot the machine, memwatch, container, lab.py try, image check, teardown.
# Usage: MODELS=<dir with the three GGUFs> run-vision.sh <evidence dir>
set -uo pipefail
LAB=$(cd "$(dirname "$0")" && pwd); REG=${REG:-$(git -C "$LAB" rev-parse --show-toplevel)}
ID=llama.cpp-vulkan-inkling-2-mini-gsq-rco-iq3-s-dspark-vision-128k-rx-9070-xt
OUT=$(realpath -m "$1"); mkdir -p "$OUT"
free -m > "$OUT/free-before.txt"; rocm-smi --showmeminfo vram > "$OUT/rocm-smi-before.txt" 2>&1
"$LAB/memwatch-amd.sh" "$OUT/memwatch.csv" & MW=$!
trap 'kill $MW 2>/dev/null; podman rm -f inkling-9070-lab >/dev/null 2>&1' EXIT
"$LAB/run-container.sh" "$ID"
SPID=$(podman inspect -f '{{.State.Pid}}' inkling-9070-lab)
( echo "t,server_vram_mib"; while kill -0 "$SPID" 2>/dev/null; do echo "$(date +%s),$("$LAB/procvram.sh" "$SPID")"; sleep 1; done ) > "$OUT/server-vram.csv" &
for i in $(seq 300); do curl -sf http://127.0.0.1:18080/health >/dev/null && break; sleep 1; done
cd "$REG"
timeout -k 30s 30m python3 lab/lab.py try ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF@f0da1097633dd7c2f5733e4077cff861be122245 \
  --model inkling-2-mini --engine "$ID" --card rx-9070-xt-16gb --on endpoint --endpoint http://127.0.0.1:18080 \
  --gpu "AMD Radeon RX 9070 XT 16GB (owner: Fedora 45, kernel 7.3, Mesa RADV 26.0.8 in the image, gfx1201)" 2>&1 | tee "$OUT/lab-try.log"
( python3 "$LAB/vision/vision-check.py"; IMG=test-card-1080p.png python3 "$LAB/vision/vision-check.py" ) | tee "$OUT/vision-check.json"
podman logs inkling-9070-lab > "$OUT/server.log" 2>&1
python3 -c "
import csv; r=list(csv.DictReader(open('$OUT/memwatch.csv')))
s=list(csv.DictReader(open('$OUT/server-vram.csv'))); print('server own peak MiB', max(int(x['server_vram_mib']) for x in s)); print('peak gpu MiB', max(int(x['gpu_used_mib']) for x in r), 'of', r[0]['gpu_total_mib'], '; min MemAvailable GB', min(float(x['mem_available_gb']) for x in r))" | tee "$OUT/peak.txt"
