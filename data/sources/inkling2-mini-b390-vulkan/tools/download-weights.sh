#!/usr/bin/env bash
# Download and SHA-256 verify the pinned lmstudio-community/Inkling-2-Mini-GGUF weights.
set -euo pipefail

DEST="${1:-$HOME/models/Inkling-2-Mini-GGUF-23c938b0}"
REPO="lmstudio-community/Inkling-2-Mini-GGUF"
REV="23c938b028945d4b0fa9f71fb603b5cd1a683e71"

MODEL_FILE="Inkling-2-Mini-Q4_K_M.gguf"
MODEL_SHA="dac3702abcb5684cbcb1fbd148d94b2d531283be974630ac61964d194db483de"
MMPROJ_FILE="mmproj-Inkling-2-Mini-BF16.gguf"
MMPROJ_SHA="45fc9cdc581dbf1adfe908ad936bcade13c53a5a47c27caaae83322902c87a6e"

mkdir -p "$DEST"

if command -v hf >/dev/null 2>&1; then
    hf download "$REPO" "$MODEL_FILE" "$MMPROJ_FILE" \
        --revision "$REV" \
        --local-dir "$DEST"
elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$REPO" "$MODEL_FILE" "$MMPROJ_FILE" \
        --revision "$REV" \
        --local-dir "$DEST"
else
    for f in "$MODEL_FILE" "$MMPROJ_FILE"; do
        echo "Downloading $f via curl..."
        curl -fL --retry 5 --retry-delay 5 -C - \
            -o "$DEST/$f" \
            "https://huggingface.co/$REPO/resolve/$REV/$f"
    done
fi

printf '%s  %s\n%s  %s\n' \
    "$MODEL_SHA" "$DEST/$MODEL_FILE" \
    "$MMPROJ_SHA" "$DEST/$MMPROJ_FILE" | sha256sum -c -

echo "Verified weights in $DEST"
