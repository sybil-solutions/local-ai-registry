#!/bin/bash
# One owner run of the vision launch: snapshot the machine, sample memory, start the container, lab.py try, image
# checks, teardown. Exits non-zero if the server never comes up, a lab gate fails or either image check fails.
# Usage: MODELS=<dir with the three GGUFs> [PCI=pci-0000:03:00.0] [DEV=/sys/class/drm/card1/device] \
#        [GPU_DESC="..."] run-vision.sh <evidence dir>
# PCI picks the card's render node (ls /dev/dri/by-path), DEV the same card's sysfs directory for the VRAM column.
set -uo pipefail
LAB=$(cd "$(dirname "$0")" && pwd)
export REG=${REG:-$(git -C "$LAB" rev-parse --show-toplevel)}
export PCI=${PCI:-pci-0000:03:00.0} DEV=${DEV:-/sys/class/drm/card1/device}
ID=llama.cpp-vulkan-inkling-2-mini-gsq-rco-iq3-s-dspark-vision-128k-rx-9070-xt
GPU_DESC=${GPU_DESC:-AMD Radeon RX 9070 XT 16GB (gfx1201)}
OUT=$(realpath -m "$1"); mkdir -p "$OUT"
free -m > "$OUT/free-before.txt"; rocm-smi --showmeminfo vram > "$OUT/rocm-smi-before.txt" 2>&1
"$LAB/memwatch-amd.sh" "$OUT/memwatch.csv" & MW=$!
SV=
trap 'kill $MW $SV 2>/dev/null; podman rm -f inkling-9070-lab >/dev/null 2>&1' EXIT
"$LAB/run-container.sh" "$ID" || { echo "container did not start" >&2; exit 1; }
SPID=$(podman inspect -f '{{.State.Pid}}' inkling-9070-lab)
( echo "t,server_vram_mib"; while kill -0 "$SPID" 2>/dev/null; do echo "$(date +%s),$("$LAB/procvram.sh" "$SPID")"; sleep 1; done ) > "$OUT/server-vram.csv" &
SV=$!
up=
for _ in $(seq 300); do curl -sf http://127.0.0.1:18080/health >/dev/null && { up=1; break; }; sleep 1; done
[[ -n $up ]] || { podman logs inkling-9070-lab > "$OUT/server.log" 2>&1; echo "server not healthy after 300 s" >&2; exit 1; }
rc=0
( cd "$REG" && timeout -k 30s 30m python3 lab/lab.py try ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF@f0da1097633dd7c2f5733e4077cff861be122245 \
  --model inkling-2-mini --engine "$ID" --card rx-9070-xt-16gb --on endpoint --endpoint http://127.0.0.1:18080 \
  --gpu "$GPU_DESC" ) 2>&1 | tee "$OUT/lab-try.log"
(( PIPESTATUS[0] == 0 )) || rc=1
: > "$OUT/vision-check.json"
for img in test-card.png test-card-1080p.png; do
  IMG=$img python3 "$LAB/vision/vision-check.py" | tee -a "$OUT/vision-check.json"
  (( PIPESTATUS[0] == 0 )) || rc=1
done
podman logs inkling-9070-lab > "$OUT/server.log" 2>&1
python3 - "$OUT" <<'EOF' | tee "$OUT/peak.txt"
import csv, sys
out = sys.argv[1]
r = list(csv.DictReader(open(f"{out}/memwatch.csv")))
s = list(csv.DictReader(open(f"{out}/server-vram.csv")))
print("server own peak MiB", max(int(x["server_vram_mib"]) for x in s))
print("peak gpu MiB", max(int(x["gpu_used_mib"]) for x in r), "of", r[0]["gpu_total_mib"],
      "; MemAvailable GB first", r[0]["mem_available_gb"], "min", min(float(x["mem_available_gb"]) for x in r))
EOF
exit $rc
