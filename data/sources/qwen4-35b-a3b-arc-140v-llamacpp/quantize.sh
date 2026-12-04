#!/usr/bin/env bash
# Requantizes UD-Q4_K_XL for Xe2 Vulkan: experts EXPERT_TYPE (default q2_K; MTP layer q4_K), dense layers q4_K, the rest
# copied. Runs as container qwen4 under guard.sh and the GPU queue lock.
#   quantize.sh OUT_NAME [EXPERT_TYPE]   (writes ~/models/qwen4-requant/OUT_NAME-0000{1,2}-of-00002.gguf)
set -euo pipefail
out=${1:?name}; et=${2:-q2_K}; mkdir -p ~/models/qwen4-requant
exec 9>/tmp/inference-hillclimb.lock; flock 9
"$(dirname "$0")/guard.sh" qwen4 "quantize-$out" & g=$!
docker run --rm --name qwen4 -v ~/models/Qwen4-35B-A3B-UD-Q4_K_XL:/models:ro -v ~/models/Qwen4-imatrix:/imatrix:ro \
  -v ~/models/qwen4-requant:/out -u "$(id -u):$(id -g)" --entrypoint /app/llama \
  ghcr.io/ggml-org/llama.cpp@sha256:625192eab33973e92002f7c3ac45b6b0887d250f18cba1541664802330087ad9 \
  quantize --allow-requantize --keep-split --imatrix /imatrix/imatrix_unsloth_qwen4.gguf \
  --output-tensor-type q4_K --token-embedding-type q4_K \
  --tensor-type 'blk\.40\.ffn_(gate|up|down)_exps=q4_K' --tensor-type "ffn_(gate|up|down)_exps=$et" \
  --tensor-type 'attn_(q|k|v|output|qkv_gate)\.weight=q4_K' \
  --tensor-type 'ssm_out=q4_K' \
  --tensor-type 'ffn_(gate|up|down)_shexp=q4_K' \
  --tensor-type 'hc_(attn|ffn)_(up|down_inject)=q4_K' \
  --tensor-type 'nextn\.(eh_proj|hc_head_up|hc_head_down)=q4_K' \
  --tensor-type 'indexer\.(q|k)_proj=bf16' \
  --tensor-type 'ple_(key|value)=bf16' --tensor-type 'ple_conv1d=f16' \
  --tensor-type 'ssm_beta_alpha=q8_0' --tensor-type 'output_hc_(up|down)=q8_0' \
  --tensor-type 'per_layer_token_embd=iq4_nl' \
  /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "/out/$out.gguf" Q2_K 6
wait $g
