#!/bin/sh
# Starts the Strata Inkling engine for Inkling 2 Mini SQ-20 on one RX 7900 XTX (gfx1100).
#
# Expects:
#   - Strata Terminal 0.2.24 (Control 0.1.72) installed at $STRATA_HOME (default ~/.local/share/strata),
#     with the engine component 0.1.73-linux-x86_64-hip-rx7900 selected, and
#   - the pinned .strata packs in $MODELS_DIR (default ./models/Inkling-2-Mini-Strata):
#       Inkling-2-Mini-SQ-20.strata   sha256 0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97
#       Inkling-2-Mini-Vision.strata  sha256 6589eff47f9c20bc3a032faa3d449f10bf4f04a84cc6b2ee8a44d51d2b6fc677
#     The pack embeds only the chat template, so the tokenizer is exported from it here.
#
# Serving shape: 32,768-token context in four slots, all 14.60 GiB of experts in VRAM, fp16 KV,
# the engine's turbo-max tail-skip preset, draft off, port 8080.
set -eu

STRATA_HOME="${STRATA_HOME:-$HOME/.local/share/strata}"
STRATA="$STRATA_HOME/terminal/current/bin/strata"
MODELS_DIR="${MODELS_DIR:-$PWD/models/Inkling-2-Mini-Strata}"
TOKENIZER_DIR="${TOKENIZER_DIR:-$PWD/models/inkling-2-mini-sq-20-tokenizer}"
ENGINE_VERSION="${ENGINE_VERSION:-0.1.73-linux-x86_64-hip-rx7900}"
ENGINE="$STRATA_HOME/components/shapes/inkling2/engine/$ENGINE_VERSION/strata-inkling"
PROFILE="${PROFILE:-strata-inkling-2-mini-sq-20-32k-4x}"
PORT="${PORT:-8080}"
CTX="${CTX:-32768}"
SLOTS="${SLOTS:-4}"
VRAM_EXPERTS_GB="${VRAM_EXPERTS_GB:-18}"

[ -x "$STRATA" ] || { echo "Strata Terminal not found at $STRATA" >&2; exit 1; }
[ -x "$ENGINE" ] || { echo "Strata Inkling engine $ENGINE_VERSION not found at $ENGINE" >&2; exit 1; }
[ -f "$MODELS_DIR/Inkling-2-Mini-SQ-20.strata" ] || { echo "SQ-20 pack not found in $MODELS_DIR" >&2; exit 1; }
[ -f "$MODELS_DIR/Inkling-2-Mini-Vision.strata" ] || { echo "vision shard not found in $MODELS_DIR" >&2; exit 1; }

if [ ! -f "$TOKENIZER_DIR/tokenizer.json" ]; then
    mkdir -p "$TOKENIZER_DIR"
    "$ENGINE" --export-tokenizer "$MODELS_DIR/Inkling-2-Mini-SQ-20.strata" "$TOKENIZER_DIR" >/dev/null
fi

python3 - "$MODELS_DIR" "$TOKENIZER_DIR" "$CTX" "$SLOTS" "$PORT" "$VRAM_EXPERTS_GB" <<'PY' > "$PWD/run-config.json"
import json
import os
import sys

pack_dir, tokenizer, ctx, slots, port, vram_experts = sys.argv[1:7]
root = os.getcwd()
config = {
    "exe": "component:strata-inkling",
    "args": [
        "--native", os.path.join(pack_dir, "Inkling-2-Mini-SQ-20.strata"),
        "--max-context", str(ctx),
        "--vision", os.path.join(pack_dir, "Inkling-2-Mini-Vision.strata"),
        "--vram-experts-gb", str(vram_experts),
        "--turbo-max",
    ],
    "cwd": root,
    "tokenizer": tokenizer,
    "model_name": "inkling-2-mini-sq-20",
    "arch": "inkling2_loop",
    "log": os.path.join(root, "strata-inkling-2-mini-sq-20-32k-4x.log"),
    "lib_dirs": [],
    "port": int(port),
    "drafting": "off",
    "parallel": int(slots),
    "backend": "hip",
    "gpu": 0,
    "host": "127.0.0.1",
    "gpus_asked": True,
}
print(json.dumps(config, indent=1))
PY

"$STRATA" profile create "$PROFILE" --from-config "$PWD/run-config.json" >/dev/null 2>&1 || true
exec "$STRATA" runtime start --profile "$PROFILE" --wait 900
