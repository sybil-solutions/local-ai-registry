#!/usr/bin/env bash
# Launch the pinned Qwen4-35B-A3B Vulkan host llama-server directly from its registry launch JSON,
# monitor Intel xe GTT + RSS + MemAvailable (with a 6 GiB safety floor),
# run unmodified lab/lab.py try --on endpoint and a standalone uncapped vision check,
# then stop the server and record all evidence.
#
# Usage:
#   LLAMA_DIR=/path/to/llama.cpp \
#   MODELS_DIR=~/models/Qwen4-35B-A3B-GGUF-85a51187 \
#   bash data/sources/qwen4-35b-a3b-b390-vulkan/tools/run-lab.sh
set -euo pipefail

REGISTRY="${REGISTRY:-$(git rev-parse --show-toplevel)}"
LAUNCH_ID="${LAUNCH_ID:-llama.cpp-vulkan-qwen4-35b-a3b-ud-q4-k-m-256k-arc-b390}"
LAUNCH_JSON="$REGISTRY/registry/launches/$LAUNCH_ID.json"
LLAMA_DIR="$(realpath "${LLAMA_DIR:?set LLAMA_DIR to the built llama.cpp checkout containing build/bin/llama-server}")"
MODELS_DIR="$(realpath "${MODELS_DIR:?set MODELS_DIR to the directory containing UD-Q4_K_M/ and mmproj-BF16.gguf}")"
OUT="$(realpath -m "${OUT:-$REGISTRY/data/sources/qwen4-35b-a3b-b390-vulkan/evidence}")"
GPU_DESC="${GPU_DESC:-Intel Arc B390 (Core Ultra X7 358H, 64 GB unified LPDDR5X)}"
MIN_MEM_AVAIL_MIB="${MIN_MEM_AVAIL_MIB:-6144}"

WEIGHTS_REF="unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c"

if [[ ! -f "$LAUNCH_JSON" ]]; then
    echo "error: launch JSON not found: $LAUNCH_JSON" >&2
    exit 1
fi
if [[ ! -x "$LLAMA_DIR/build/bin/llama-server" ]]; then
    echo "error: llama-server not found or not executable at $LLAMA_DIR/build/bin/llama-server" >&2
    exit 1
fi
if [[ ! -f "$MODELS_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" || \
      ! -f "$MODELS_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf" || \
      ! -f "$MODELS_DIR/mmproj-BF16.gguf" ]]; then
    echo "error: expected UD-Q4_K_M shards and mmproj-BF16.gguf in $MODELS_DIR" >&2
    exit 1
fi

# Single-GPU-job guard: refuse if another llama process is already active
if pgrep -x llama-server >/dev/null 2>&1 || pgrep -x llama-bench >/dev/null 2>&1 || pgrep -x test-backend-ops >/dev/null 2>&1; then
    echo "error: another llama/ggml GPU process is running; stop it first" >&2
    exit 75
fi

# Verify llama.cpp checkout commit matches launch install pin
EXPECTED_COMMIT="$(python3 -c 'import json,sys; u=json.load(open(sys.argv[1]))["install"]; print(u.rsplit("/",1)[-1])' "$LAUNCH_JSON")"
ACTUAL_COMMIT="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
    echo "error: LLAMA_DIR HEAD ($ACTUAL_COMMIT) != launch install commit ($EXPECTED_COMMIT)" >&2
    exit 1
fi

PORT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["port"])' "$LAUNCH_JSON")"

mkdir -p "$OUT"

# Create a clean staging directory with symlinks matching the exact relative paths in launch.command
STAGE="$(mktemp -d)"
ln -s "$LLAMA_DIR" "$STAGE/llama.cpp"
mkdir -p "$STAGE/models"
ln -s "$MODELS_DIR" "$STAGE/models/Qwen4-35B-A3B-GGUF-85a51187"

# Capture host metadata snapshot
python3 - "$OUT/host.json" "$ACTUAL_COMMIT" <<'PY'
import json, platform, subprocess, sys
def run(cmd):
    try: return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return None
mem = {}
with open("/proc/meminfo") as f:
    for line in f:
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            mem[k] = v.strip()
info = {
    "kernel": platform.release(),
    "arch": platform.machine(),
    "os": run(["bash", "-c", "grep '^PRETTY_NAME=' /etc/os-release | cut -d= -f2- | tr -d '\"'"]),
    "cpu": run(["bash", "-c", "awk -F': ' '/model name/{print $2; exit}' /proc/cpuinfo"]),
    "mesa": run(["pacman", "-Q", "mesa", "vulkan-intel"]),
    "power_profile": run(["powerprofilesctl", "get"]),
    "llama_commit": sys.argv[2],
    "meminfo_before": mem,
}
with open(sys.argv[1], "w") as out:
    json.dump(info, out, indent=2)
    out.write("\n")
PY

# Read exact argv and env from the registry launch JSON
mapfile -t CMD < <(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["command"]))' "$LAUNCH_JSON")
mapfile -t ENVS < <(python3 -c 'import json,sys; print("\n".join(f"{k}={v}" for k,v in (json.load(open(sys.argv[1])).get("env") or {}).items()))' "$LAUNCH_JSON")

printf '%s %s\n' "${ENVS[*]}" "${CMD[*]}" > "$OUT/rendered-launch.txt"

MEM_PID=""
SRV_PID=""
cleanup() {
    if [[ -n "$MEM_PID" ]]; then
        kill "$MEM_PID" 2>/dev/null || true
        wait "$MEM_PID" 2>/dev/null || true
    fi
    if [[ -n "$SRV_PID" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "$SRV_PID" 2>/dev/null || break
            sleep 0.5
        done
        kill -KILL "$SRV_PID" 2>/dev/null || true
        wait "$SRV_PID" 2>/dev/null || true
    fi
    rm -rf "$STAGE"
}
trap cleanup EXIT

# Baseline MemAvailable before server start
MEM_START_MIB="$(awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo)"
echo "ts_epoch,mem_avail_mib,mem_drop_mib,swap_used_mib,gtt_resident_mib,proc_rss_mib" > "$OUT/memwatch.csv"

echo "Starting host llama-server from $LAUNCH_ID..."
(
    cd "$STAGE"
    exec env "${ENVS[@]}" "${CMD[@]}"
) > "$OUT/server.log" 2>&1 &
SRV_PID=$!

# Background 1 Hz memory watcher with 6 GiB MemAvailable floor guard
(
    while kill -0 "$SRV_PID" 2>/dev/null; do
        ts="$(date +%s)"
        read -r avail_mib swap_used_mib < <(awk '
            /^MemAvailable:/{a=$2/1024}
            /^SwapTotal:/{st=$2/1024}
            /^SwapFree:/{sf=$2/1024}
            END{printf "%d %d\n", a, st-sf}
        ' /proc/meminfo)
        drop_mib=$(( MEM_START_MIB - avail_mib ))
        rss_mib="$(awk '/^VmRSS:/{printf "%d", $2/1024}' "/proc/$SRV_PID/status" 2>/dev/null || echo 0)"
        gtt_mib="$(cat /proc/"$SRV_PID"/fdinfo/* 2>/dev/null | awk '
            /^drm-resident-gtt:/{
                v=$2; if($3=="KiB") v/=1024; else if($3=="GiB") v*=1024;
                if(v>m) m=v
            }
            END{printf "%d", m+0}
        ')"
        printf '%s,%d,%d,%d,%d,%d\n' "$ts" "$avail_mib" "$drop_mib" "$swap_used_mib" "$gtt_mib" "$rss_mib" >> "$OUT/memwatch.csv"
        if (( avail_mib < MIN_MEM_AVAIL_MIB )); then
            echo "[memwatch] EMERGENCY: MemAvailable ${avail_mib} MiB < floor ${MIN_MEM_AVAIL_MIB} MiB — killing llama-server ($SRV_PID)" >&2
            kill -KILL "$SRV_PID" 2>/dev/null || true
            exit 99
        fi
        sleep 1
    done
) &
MEM_PID=$!

ready=0
for i in $(seq 1 600); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        echo "error: llama-server exited early; see $OUT/server.log" >&2
        tail -n 40 "$OUT/server.log" >&2
        exit 1
    fi
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "healthy after ${i}s" | tee "$OUT/load.txt"
        ready=1
        break
    fi
    sleep 1
done
if (( ready == 0 )); then
    echo "error: server did not become healthy within 600s" >&2
    exit 1
fi

echo "Running unmodified lab/lab.py try --on endpoint..."
(
    cd "$REGISTRY"
    python3 lab/lab.py try "$WEIGHTS_REF" \
        --model qwen4-35b-a3b \
        --engine "$LAUNCH_ID" \
        --card intel-arc-b390-64gb \
        --on endpoint \
        --endpoint "http://127.0.0.1:$PORT" \
        --gpu "$GPU_DESC"
) 2>&1 | tee "$OUT/lab-try.log"

echo "Running uncapped vision check (solid red 64x64 PNG)..."
python3 - "$PORT" "$OUT/vision.json" <<'PY'
import base64, json, struct, sys, urllib.request, zlib

def make_red_png(w=64, h=64):
    raw = b"".join(b"\x00" + (b"\xff\x00\x00" * w) for _ in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

b64 = base64.b64encode(make_red_png()).decode("ascii")
body = {
    "model": "qwen4-35b-a3b",
    "temperature": 0.6,
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "What single color is this image? Reply with one word."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ],
    }],
}
req = urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=300) as r:
    resp = json.loads(r.read())
with open(sys.argv[2], "w") as out:
    json.dump(resp, out, indent=2)
    out.write("\n")
c = resp["choices"][0]
print("vision:", repr(c["message"].get("content")), "finish:", c.get("finish_reason"))
PY

echo "Peak memory summary:"
awk -F, 'NR>1 {
    if ($3 > max_drop) max_drop = $3;
    if ($5 > max_gtt)  max_gtt  = $5;
    if ($6 > max_rss)  max_rss  = $6;
    if (min_avail == "" || $2 < min_avail) min_avail = $2;
    if ($4 > max_swap) max_swap = $4;
} END {
    printf "  min_mem_avail=%d MiB  max_mem_drop=%d MiB (%.2f GiB)  max_gtt=%d MiB (%.2f GiB)  max_rss=%d MiB (%.2f GiB)  max_swap_used=%d MiB\n",
           min_avail, max_drop, max_drop/1024, max_gtt, max_gtt/1024, max_rss, max_rss/1024, max_swap;
}' "$OUT/memwatch.csv" | tee "$OUT/memwatch-summary.txt"
