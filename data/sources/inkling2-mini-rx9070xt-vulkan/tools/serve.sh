#!/bin/sh
# Inkling 2 Mini GSQ-RCO IQ3_S on the RX 9070 XT, official llama.cpp b12927 ROCm.
# Env knobs for tuning: MODEL MMPROJ OT CTX UB KV DRAFT(dspark|none) NMAX DUB VISION(0|1). Logs to logs/server-<tag>.log.
cd "$(dirname "$0")"
CTX=${CTX:-131072}; UB=${UB:-512}; KV=${KV:-q8_0}; DRAFT=${DRAFT:-dspark}; NMAX=${NMAX:-3}; DUB=${DUB:-128}
BIN=llama-b12927; DEV=ROCm0; [ "${BACKEND:-rocm}" = vk ] && BIN=vk/llama-b12927 && DEV=Vulkan0
M=models/Inkling-2-Mini-GSQ-RCO-GGUF-f0da1097
MODEL=${MODEL:-$M/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf}; MMPROJ=${MMPROJ:-$M/mmproj-Inkling-2-Mini-BF16.gguf}
set -- -m $MODEL --device $DEV -ngl all -fa on --fit off -c $CTX -np 1 \
  -ctk $KV -ctv $KV -ub $UB -b $(( UB > 2048 ? UB : 2048 )) --cache-ram 0 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --jinja --alias inkling-2-mini --host 127.0.0.1 --port 18080
[ "${VISION:-0}" = 1 ] && set -- "$@" --mmproj $MMPROJ
[ "$DRAFT" = dspark ] && set -- "$@" -md $M/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark \
  --spec-draft-n-max $NMAX -ngld all -ctkd $KV -ctvd $KV --spec-draft-n-ubatch $DUB
# OT: a tensor-override regex, e.g. experts of the non-loop blocks to CPU
[ -n "$OT" ] && set -- "$@" -ot "$OT"
[ -n "$EXTRA" ] && set -- "$@" $EXTRA
exec env LD_LIBRARY_PATH=$BIN $BIN/llama-server "$@"
