#!/usr/bin/env bash
# The tuning table: the same launch with one setting changed at a time.
#
#   tools/bench-matrix.sh
#
# llama.cpp takes the *first* occurrence of a flag, so a changed setting needs its own
# launch file: each row below is a copy of the launch with one value replaced.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WS="$(cd "$HERE/../../../../.." && pwd)"
export LAUNCH="$WS/local-ai-registry/registry/launches/llama.cpp-vulkan-swift-1.5-qwen3.8-27b-iq3-s-mtp-128k-rx-7900-xtx.json"
export MODELS="$WS/models"
export ROOTFS="$WS/image/rootfs"
export RUNNER=docker
export SKIPCTX=1
export DECODE=1
OUT="${OUT:-$HERE/bench-launches}"
mkdir -p "$OUT"

variant() {  # variant <tag> <source launch> <flag> <value>
  python3 - "$2" "$OUT/$1.json" "$3" "$4" <<'PY'
import json, sys
src, dst, flag, value = sys.argv[1:5]
d = json.load(open(src))
args = d["args"]
i = args.index(flag)
args[i + 1] = value
d["id"] = d["id"] + "-" + flag.strip("-").replace("-", "") + "-" + value
json.dump(d, open(dst, "w"), indent=2)
PY
  echo "# $3 $4 -> $OUT/$1.json" >&2
}

run() {  # run <tag> <launch file>
  local tag="$1" launch="$2"
  TAG="$tag" LAUNCH="$launch" python3 "$HERE/bench.py" 2>&1 | grep -vE "loaded:" || true
}

run base "$LAUNCH"

variant kv-q8 "$LAUNCH" --cache-type-k q8_0
variant kv-q8 "$OUT/kv-q8.json" --cache-type-v q8_0
run kv-q8 "$OUT/kv-q8.json"

variant no-mtp "$LAUNCH" --spec-type none
run no-mtp "$OUT/no-mtp.json"

variant ub1024 "$LAUNCH" -ub 1024
run ub1024 "$OUT/ub1024.json"

variant t16 "$LAUNCH" -t 16
run t16 "$OUT/t16.json"

variant mtp2 "$LAUNCH" --spec-draft-n-max 2
run mtp2 "$OUT/mtp2.json"
