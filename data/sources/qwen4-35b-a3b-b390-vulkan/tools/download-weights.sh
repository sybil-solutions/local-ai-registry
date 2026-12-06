#!/usr/bin/env bash
# Download and SHA-256 verify the pinned unsloth/Qwen4-35B-A3B-GGUF weights.
set -euo pipefail

DEST="${1:-$HOME/models/Qwen4-35B-A3B-GGUF-85a51187}"
REPO="unsloth/Qwen4-35B-A3B-GGUF"
REV="85a51187d937d87d799be9a10fa30732ee31432c"

SHARD1_FILE="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SHARD1_SHA="e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76"
SHARD2_FILE="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
SHARD2_SHA="419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
MMPROJ_FILE="mmproj-BF16.gguf"
MMPROJ_SHA="db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"

mkdir -p "$DEST/UD-Q4_K_M"

if command -v hf >/dev/null 2>&1; then
    hf download "$REPO" "$SHARD1_FILE" "$SHARD2_FILE" "$MMPROJ_FILE" \
        --revision "$REV" \
        --local-dir "$DEST"
elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$REPO" "$SHARD1_FILE" "$SHARD2_FILE" "$MMPROJ_FILE" \
        --revision "$REV" \
        --local-dir "$DEST"
else
    for f in "$SHARD1_FILE" "$SHARD2_FILE" "$MMPROJ_FILE"; do
        echo "Downloading $f via curl..."
        curl -fL --retry 5 --retry-delay 5 -C - \
            -o "$DEST/$f" \
            "https://huggingface.co/$REPO/resolve/$REV/$f"
    done
fi

printf '%s  %s\n%s  %s\n%s  %s\n' \
    "$SHARD1_SHA" "$DEST/$SHARD1_FILE" \
    "$SHARD2_SHA" "$DEST/$SHARD2_FILE" \
    "$MMPROJ_SHA" "$DEST/$MMPROJ_FILE" | sha256sum -c -

echo "Verified weights in $DEST"
