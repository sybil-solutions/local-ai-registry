#!/bin/bash
# One owner run of the vision launch: snapshot the machine, sample memory, start the container, lab.py try, image
# checks, teardown. Exits non-zero if the VRAM counters can't be read, the server never comes up, a lab gate fails,
# either image check fails or the evidence can't be written. lab.py try writes the recipe when the gates pass, before
# the image checks; if an image check fails, the recipe is put back as it was.
# Usage: MODELS=<dir with the three GGUFs> [DEV=/sys/class/drm/card1/device] [GPU_DESC="..."] run-vision.sh <evidence dir>
# DEV is the card's sysfs device directory, for the VRAM column (check /sys/class/drm/card*/device/vendor).
set -uo pipefail
LAB=$(cd "$(dirname "$0")" && pwd)
export REG=${REG:-$(git -C "$LAB" rev-parse --show-toplevel)}
export DEV=${DEV:-/sys/class/drm/card1/device}
ID=llama.cpp-vulkan-inkling-2-mini-gsq-rco-iq3-s-dspark-vision-128k-rx-9070-xt
RECIPE=$REG/registry/recipes/amd/rx-9070-xt-16gb/inkling-2-mini.llama.cpp.128k.vision.json
GPU_DESC=${GPU_DESC:-AMD Radeon RX 9070 XT 16GB (gfx1201)}
[[ -r $DEV/mem_info_vram_used && -r $DEV/mem_info_vram_total ]] || { echo "can't read VRAM counters in DEV=$DEV" >&2; exit 1; }
OUT=$(realpath -m "$1"); mkdir -p "$OUT" || exit 1
free -m > "$OUT/free-before.txt" || { echo "can't write to $OUT" >&2; exit 1; }
rocm-smi --showmeminfo vram > "$OUT/rocm-smi-before.txt" 2>&1 || echo "rocm-smi failed; see $OUT/rocm-smi-before.txt" >&2
"$LAB/memwatch-amd.sh" "$OUT/memwatch.csv" & MW=$!
SV= SAVED=$(mktemp) || { echo "mktemp failed" >&2; exit 1; }
HAD=0
if [[ -e $RECIPE ]]; then cp "$RECIPE" "$SAVED" || { echo "can't back up $RECIPE" >&2; exit 1; }; HAD=1; fi
trap 'kill $MW $SV 2>/dev/null; podman rm -f inkling-9070-lab >/dev/null 2>&1; rm -f "$SAVED"' EXIT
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
  --gpu "$GPU_DESC" ) 2>&1 | tee "$OUT/lab-try.log" || rc=1
img_rc=0
: > "$OUT/vision-check.json" || rc=1
for img in test-card.png test-card-1080p.png; do
  IMG=$img python3 "$LAB/vision/vision-check.py" | tee -a "$OUT/vision-check.json" || img_rc=1
done
if (( img_rc )); then
  rc=1
  if (( HAD )); then restored=$(cp "$SAVED" "$RECIPE" && echo yes); else restored=$(rm -f "$RECIPE" && echo yes); fi
  [[ $restored == yes ]] && echo "an image check failed: the recipe is back as it was before this run" >&2 ||
    echo "an image check failed, and putting the recipe back failed too: check $RECIPE" >&2
fi
podman logs inkling-9070-lab > "$OUT/server.log" 2>&1 || rc=1
python3 - "$OUT" <<'EOF' | tee "$OUT/peak.txt" || rc=1
import csv, sys
out = sys.argv[1]
r = list(csv.DictReader(open(f"{out}/memwatch.csv")))
s = list(csv.DictReader(open(f"{out}/server-vram.csv")))
gb = lambda v: float(v) * 1.024  # memwatch's column is kB / 10^6, as in the recipe kit; this is decimal GB
print("server own peak MiB", max(int(x["server_vram_mib"]) for x in s))
print("peak gpu MiB", max(int(x["gpu_used_mib"]) for x in r), "of", r[0]["gpu_total_mib"])
print("MemAvailable GB (decimal) first %.2f min %.2f" % (gb(r[0]["mem_available_gb"]), min(gb(x["mem_available_gb"]) for x in r)))
EOF
exit $rc
