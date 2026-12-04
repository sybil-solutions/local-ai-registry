#!/bin/bash
# One owner run of the EXL3 host launch: snapshot the machine, sample memory, start serve/run_tabby_inkling.sh from an
# installed exl3-rdna4-recipes checkout, lab.py try, image checks, extra checks, stop the server.
#
# Before anything starts, it checks that the build is the one the launch pins, and records it in build.txt:
#   - the recipe checkout is at the launch's install commit, with no changes to tracked files
#   - exllamav3/ is at setup/versions.sh's EXLLAMAV3_COMMIT (read with the caller's environment cleared) with exactly
#     patches/exllamav3-rdna4.patch applied: the changed and added files are the patch's, and their contents equal
#     that commit with the patch applied
#   - the exllamav3_ext the recipe's venv imports is the one in exllamav3/, built after those files were last written
#   - tabbyAPI/ is at TABBY_COMMIT with no changes to tracked files, and tabbyAPI/config.yml is still the
#     serve/config.example.yml that setup/install_tabby.sh wrote (the Inkling config is merged over it)
#   - none of CTX, BATCH, DRAFT, INKLING_CONFIG, VENV, PYTHONPATH, PYTORCH_*_ALLOC_CONF,
#     PYTORCH_NO_*_MEMORY_CACHING, LONG_TOKENS, LONG_MIN, EXL3_*, EXLLAMAV3_* or TABBY_* (which includes TabbyAPI's
#     own TABBY_<SECTION>_<FIELD> settings) in the caller's environment
# The long-prompt check always runs (LONG=1).
#
# Exits non-zero if any check above fails, the VRAM counters can't be read, the server never comes up, a lab gate,
# either image check or an extra check fails, or the evidence can't be written. lab.py try writes the recipe when the
# gates pass; the runner sets that aside and installs it only once everything has passed, so a run that fails or
# stops early (Ctrl-C, or a timeout that sends SIGTERM) leaves the recipe as it was. A SIGKILL of the runner can't be
# caught, and lab.py and the server keep running, so the recipe may still be written: check it and stop the server
# after a killed run.
# Usage: RECIPE_DIR=<exl3-rdna4-recipes checkout, set up per its README> [DEV=/sys/class/drm/card1/device] \
#        [GPU_DESC="..."] run-exl3.sh <evidence dir>
# DEV is the card's sysfs device directory, for the VRAM column (check /sys/class/drm/card*/device/vendor).
set -uo pipefail
LAB=$(cd "$(dirname "$0")" && pwd)
export REG=${REG:-$(git -C "$LAB" rev-parse --show-toplevel)}
export DEV=${DEV:-/sys/class/drm/card1/device}
RECIPE_DIR=$(cd "${RECIPE_DIR:?set RECIPE_DIR to the exl3-rdna4-recipes checkout}" && pwd)
ID=exllamav3-rdna4-inkling-2-mini-exl3-sc3.6bpw-dflash2-vision-128k-rx-9070-xt-16gb
RECIPE=$REG/registry/recipes/amd/rx-9070-xt-16gb/inkling-2-mini.exllamav3.128k.json
GPU_DESC=${GPU_DESC:-AMD Radeon RX 9070 XT 16GB (gfx1201)}
URL=http://127.0.0.1:8096
die() { echo "$*" >&2; exit 1; }
[[ -r $DEV/mem_info_vram_used && -r $DEV/mem_info_vram_total ]] || die "can't read VRAM counters in DEV=$DEV"
curl -s -o /dev/null "$URL/v1/models" && die "something already answers on $URL"
# EXLLAMAV3_*/TABBY_COMMIT would move the pins versions.sh reports, TABBY_<SECTION>_<FIELD> is a TabbyAPI settings
# source of its own, VENV and PYTHONPATH pick other Python code, LONG_* would shrink the long check. CTX, BATCH,
# DRAFT and INKLING_CONFIG make serve/run_tabby_inkling.sh serve another context, request count, drafter or config
# file; the PYTORCH_* ones change how PyTorch holds VRAM.
for v in CTX BATCH DRAFT INKLING_CONFIG VENV PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF \
         PYTORCH_NO_CUDA_MEMORY_CACHING PYTORCH_NO_HIP_MEMORY_CACHING LONG_TOKENS LONG_MIN \
         $(compgen -e | grep -E '^(EXL3_|EXLLAMAV3_|TABBY_)'); do
  [[ -z ${!v:-} ]] || die "unset $v: the proof must be for the pinned build and its own settings"
done
export LONG=1

# The build
PIN=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["install"].rsplit("/", 1)[1])' "$REG/registry/launches/$ID.json") || exit 1
HEAD=$(git -C "$RECIPE_DIR" rev-parse HEAD)
[[ $HEAD == "$PIN" ]] || die "recipe checkout is at $HEAD, the launch pins $PIN"
[[ -z $(git -C "$RECIPE_DIR" status --porcelain --untracked-files=no) ]] || die "recipe checkout has changes to tracked files"
eval "$(cd "$RECIPE_DIR" && env -i PATH="$PATH" HOME="$HOME" bash -c 'source setup/versions.sh; echo "EXC=$EXLLAMAV3_COMMIT PATCH=$EXLLAMAV3_PATCH TBC=$TABBY_COMMIT"')"
E=$RECIPE_DIR/exllamav3 T=$RECIPE_DIR/tabbyAPI P=$RECIPE_DIR/$PATCH
[[ $(git -C "$E" rev-parse HEAD) == "$EXC" ]] || die "exllamav3/ isn't at $EXC"
want=$(grep '^diff --git ' "$P" | awk '{print $3}' | sed 's#^a/##' | sort)
have=$(git -C "$E" status --porcelain --untracked-files=all | awk '{print $2}' |
  grep -vE '\.hip$|_hip\.(h|cuh|cpp)$|(^|/)build/|\.so$|\.egg-info|__pycache__|__disk_lru_cache__' | sort)
[[ $want == "$have" ]] || die "exllamav3/ has changes beyond $PATCH: $(comm -3 <(echo "$want") <(echo "$have") | tr -d '\t' | tr '\n' ' ')"
# Contents: HEAD with the patch applied, in a throwaway index, must equal the working files byte for byte.
IDX=$(mktemp) || die "mktemp failed"
GIT_INDEX_FILE=$IDX git -C "$E" read-tree HEAD && GIT_INDEX_FILE=$IDX git -C "$E" apply --cached "$P" &&
  GIT_INDEX_FILE=$IDX git -C "$E" diff --quiet -- $want
same=$?; rm -f "$IDX"
(( same == 0 )) || die "exllamav3/ files differ from $EXC with $PATCH applied"
# The extension the server imports (run_tabby.sh puts exllamav3/ first on PYTHONPATH, in the recipe's venv), built
# after every patched file was last written.
SO=$(cd "$E" && PYTHONPATH=$E "$RECIPE_DIR/.venv/bin/python" -c 'import importlib.util as u; print(u.find_spec("exllamav3_ext").origin)') ||
  die "the recipe's venv can't find exllamav3_ext"
[[ $SO == "$E"/exllamav3_ext*.so ]] || die "the venv imports exllamav3_ext from $SO, not from exllamav3/"
newer=$(cd "$E" && find $want -newer "$SO" 2>/dev/null)
[[ -z $newer ]] || die "exllamav3/ files changed after the extension was built: $newer"
[[ $(git -C "$T" rev-parse HEAD) == "$TBC" ]] || die "tabbyAPI/ isn't at $TBC"
[[ -z $(git -C "$T" status --porcelain --untracked-files=no) ]] || die "tabbyAPI/ has changes to tracked files"
cmp -s "$T/config.yml" "$RECIPE_DIR/serve/config.example.yml" || die "tabbyAPI/config.yml differs from serve/config.example.yml"

OUT=$(realpath -m "$1"); mkdir -p "$OUT" || exit 1
free -m > "$OUT/free-before.txt" || die "can't write to $OUT"
rocm-smi --showmeminfo vram > "$OUT/rocm-smi-before.txt" 2>&1 || echo "rocm-smi failed; see $OUT/rocm-smi-before.txt" >&2
{ echo "recipe $HEAD (tracked files clean)"
  echo "exllamav3 $(git -C "$E" rev-parse HEAD) + $PATCH (sha256 $(sha256sum "$P" | cut -c1-16)), files: $(echo $have)"
  echo "extension $(basename "$SO") sha256 $(sha256sum "$SO" | cut -c1-16), built $(date -r "$SO" '+%F %T %z')"
  echo "tabbyAPI $(git -C "$T" rev-parse HEAD) (tracked files clean), config.yml == serve/config.example.yml"
} > "$OUT/build.txt" || die "can't write to $OUT"

"$LAB/memwatch-amd.sh" "$OUT/memwatch.csv" & MW=$!
SV= SRV= SAVED=$(mktemp) NEW=$(mktemp) || die "mktemp failed"
HAD=0 tried=0 passed=0
if [[ -e $RECIPE ]]; then cp "$RECIPE" "$SAVED" || die "can't back up $RECIPE"; HAD=1; fi
put_back() { if (( HAD )); then cp "$SAVED" "$RECIPE"; else rm -f "$RECIPE"; fi; }
# lab.py try writes the recipe when its gates pass. The runner moves that aside at once and puts the previous recipe
# back, and installs the new one only after every check has passed, so a run that fails or stops early (Ctrl-C,
# a timeout that sends SIGTERM) leaves the recipe as it was. The EXIT trap covers the moment between the write and the
# swap. A SIGKILL, which no trap sees, can leave the recipe written or half-copied (see the header).
trap 'kill $MW $SV 2>/dev/null; [[ -n $SRV ]] && { kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; }
      (( tried && !passed )) && put_back; rm -f "$SAVED" "$NEW"' EXIT
trap 'exit 130' INT; trap 'exit 143' TERM
"$RECIPE_DIR/serve/run_tabby_inkling.sh" > "$OUT/server.log" 2>&1 & SRV=$!
( echo "t,server_vram_mib"; while kill -0 "$SRV" 2>/dev/null; do echo "$(date +%s),$("$LAB/procvram.sh" "$SRV")"; sleep 1; done ) > "$OUT/server-vram.csv" &
SV=$!
up=
for _ in $(seq 600); do
  kill -0 "$SRV" 2>/dev/null || break
  [[ -f $T/api_tokens.yml ]] && KEY=$(awk '/^api_key:/{print $2}' "$T/api_tokens.yml") &&
    curl -sf -H "Authorization: Bearer $KEY" "$URL/v1/models" >/dev/null && { up=1; break; }
  sleep 1
done
[[ -n $up ]] || die "server not up after 600 s (see $OUT/server.log)"
export LAB_API_KEY=$KEY
rc=0
tried=1
( cd "$REG" && timeout -k 30s 30m python3 lab/lab.py try turboderp/Inkling-2-Mini-exl3@91947fcbe5fc5a5486ca85f23979d39808a4d58f \
  --model inkling-2-mini --engine "$ID" --card rx-9070-xt-16gb --on endpoint --endpoint "$URL" \
  --gpu "$GPU_DESC" ) 2>&1 | tee "$OUT/lab-try.log" || rc=1
if (( rc == 0 )); then cp "$RECIPE" "$NEW" || rc=1; fi
put_back || { echo "putting the previous recipe back failed: check $RECIPE" >&2; exit 1; }
: > "$OUT/vision-check.json" || rc=1
for img in test-card.png test-card-1080p.png; do
  IMG=$img python3 "$LAB/vision/vision-check.py" "$URL" | tee -a "$OUT/vision-check.json" || rc=1
done
python3 "$LAB/extra-checks.py" "$URL" | tee "$OUT/extra-checks.json" || rc=1
kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; SRV=
python3 - "$OUT" <<'EOF' | tee "$OUT/peak.txt" || rc=1
import csv, sys
out = sys.argv[1]
r = list(csv.DictReader(open(f"{out}/memwatch.csv")))
s = [x for x in csv.DictReader(open(f"{out}/server-vram.csv")) if x["server_vram_mib"]]
gb = lambda v: float(v) * 1.024  # memwatch's column is kB / 10^6, as in the recipe kit; this is decimal GB
print("server own peak MiB", max(int(x["server_vram_mib"]) for x in s))
print("peak gpu MiB", max(int(x["gpu_used_mib"]) for x in r), "of", r[0]["gpu_total_mib"])
print("MemAvailable GB (decimal) first %.2f min %.2f" % (gb(r[0]["mem_available_gb"]), min(gb(x["mem_available_gb"]) for x in r)))
EOF
if (( rc == 0 )); then
  cp "$NEW" "$RECIPE" && passed=1 || { echo "installing the new recipe failed: check $RECIPE" >&2; rc=1; }
else
  echo "the run didn't pass everything: the recipe is as it was before it" >&2
fi
exit $rc
