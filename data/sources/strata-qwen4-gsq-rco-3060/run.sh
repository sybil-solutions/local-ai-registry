#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
root="$repo/strata-qwen4-3060"
mkdir -p "$root"
root=$(cd -- "$root" && pwd -P)
control="$root/control"
engine="$root/engine"
data="$root/prepared"
weights="$root/weights"
model="$weights/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
ngram="$weights/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
release=https://github.com/Niko1221/Strata/releases/download/v0.2.29
control_commit=c6957016d3345de2c4e1c8121cbf5f11dc6e0250

verify() {
    printf '%s  %s\n' "$1" "$2" | sha256sum -c
}

verify_install() {
    [[ -f "$control/COMMIT" && "$(cat "$control/COMMIT")" == "$control_commit" ]]
    verify 3add5eaac248f1c29ed9f5f6b68484511015993ec2aa702b3992d31c0bab0ade "$engine/strata"
    verify 369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25 "$control/data/draft_vocab_en.bin"
}

verify_prepared() {
    local dir=$1
    verify 9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b "$dir/trunk40-GSQ-RCO-IQ3_XXS.gguf"
    verify 91a03984bc98782ae1f8c616a865c805259c8e475168672500ab553d703fb561 "$dir/pack/dense.bin"
    verify be67c0e7372c57767720ff54d98b03f1f80cebee69d36f60e9fb0ef109d6418a "$dir/pack/index.txt"
    verify 1ae9efca646847dce9b0475f8b06614f8288f46aba969dfe1b9703c942fee4c8 "$dir/pack/native_experts.txt"
    verify cb512f573d974727a837ff88e91bc34069fe51882e778d8618a97375dea05bea "$dir/mtp/dense.bin"
    verify b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91 "$dir/mtp/draft_vocab.bin"
    verify c123e97c0b9d763cb3954f72882f55e6d3319ca54f586571283e834df0298f4b "$dir/mtp/experts.bin"
    verify 2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c "$dir/expert-profile.bin"
}

component() {
    local name=$1 archive=$2 digest=$3 destination=$4
    if [[ ! -f "$root/$name.tar.gz" ]]; then
        curl -fL --retry 3 "$release/$archive" -o "$root/$name.download"
        verify "$digest" "$root/$name.download"
        mv -- "$root/$name.download" "$root/$name.tar.gz"
    fi
    verify "$digest" "$root/$name.tar.gz"
    if [[ ! -d "$destination" ]]; then
        local stage
        stage=$(mktemp -d "$root/$name.XXXXXXXX")
        tar --no-same-owner -xzf "$root/$name.tar.gz" -C "$stage"
        mv -T -- "$stage" "$destination"
    fi
}

if [[ "${1:-}" == --install ]]; then
    component control strata-control-0.1.77-linux-x86_64.tar.gz \
        211d41214fe31399e2e84acf320ce56c974bf5eb5c000853a5e55165f6c9bc82 "$control"
    component engine strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda13.tar.gz \
        d158125045a892f4e403f633b00c272c32ff5de99dbc5c36f4581b9a098c7c41 "$engine"
    verify_install
    exit
fi

py="$control/python/bin/python3.12"
if [[ "${1:-}" == --prepare ]]; then
    verify_install
    verify 6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033 "$model"
    verify 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e "$ngram"
    if [[ ! -d "$data" ]]; then
        stage=$(mktemp -d "$root/prepare.XXXXXXXX")
        "$py" "$control/tools/qwen4_split_gguf.py" --gguf "$model" --out "$stage/trunk40-GSQ-RCO-IQ3_XXS.gguf"
        "$py" "$control/tools/iq_pack.py" --gguf "$stage/trunk40-GSQ-RCO-IQ3_XXS.gguf" --out "$stage/pack" --compat-bf16
        "$py" "$control/tools/qwen4_mtp_rt.py" --gguf "$model" --out "$stage/mtp" --experts native
        cp -- "$control/data/draft_vocab.bin" "$stage/mtp/draft_vocab.bin"
        PYTHONPATH="$control" "$py" - "$stage/expert-profile.bin" <<'PY'
import sys
from strata_control.qwen4_family import write_uniform_profile
write_uniform_profile(sys.argv[1])
PY
        verify_prepared "$stage"
        mv -T -- "$stage" "$data"
    else
        verify_prepared "$data"
    fi
    exit
fi

if [[ $# != 0 ]]; then
    printf 'Usage: %s [--install|--prepare]\n' "${0##*/}" >&2
    exit 2
fi
if [[ ! -x "$py" || ! -x "$engine/strata" ]]; then
    bash "$0" --install
else
    verify_install
fi
if [[ ! -d "$data" ]]; then
    bash "$0" --prepare
else
    verify 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e "$ngram"
    verify_prepared "$data"
fi
profile="$repo/registry/launches/strata-qwen4-35b-a3b-gsq-rco-iq3xxs-256k-rtx-3060-12gb.json"
"$py" - "$root" "$profile" <<'PY'
import json
from pathlib import Path
import sys

root, profile = map(Path, sys.argv[1:])
launch = json.loads(profile.read_text())
text = launch["config"]["text"]
# The checked-in template and the SDK's rendered template describe the same launch.
config = json.loads(text.replace("@ROOT@", json.dumps(str(root))[1:-1]))
(root / "serve.json").write_text(json.dumps(config, indent=2) + "\n")
PY
cd "$control"
exec "$py" -m serve.server --engine strata --config "$root/serve.json" \
    --host 127.0.0.1 --port 18094 --parallel 1 --shutdown-timeout 30
