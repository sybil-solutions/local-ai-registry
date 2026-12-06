#!/bin/bash
# ab_runner.sh [variant...] - restart the Ultra server per A/B profile and run the
# short bench (c1 median + 4K prefill). Results append to ledger.jsonl / ab-run.log.
#
# The baseline is run first and last as the control on both sides.
set -u
AB=<data>/registry/data/sources/mi50-32gb/qwen4-35b-a3b-ultra-128k
BENCH=<data>/skills/inference-optimisation-skill/skills/inference-optimisation/scripts/bench.py
INST=<home>/.local/share/strata/install
ULTRA=<data>/Ultra
VARS=${*:-"baseline nomtp fused graph fused-graph spec1 spec3 chunk2048 chunk4096 k8v4 q4 onestream baseline2"}

cd "$AB" || exit 1
for v in $VARS; do
  echo "===== $v $(date +%H:%M:%S) =====" | tee -a ab-run.log
  bash "$ULTRA/stop_ultra.sh" >/dev/null 2>&1
  if ! bash "$ULTRA/start_profile.sh" "$INST/strata-qwen4-35b-a3b-ultra-ab-$v.json" "<data>/logs/ultra-ab-$v.log" > /tmp/start-$v.log 2>&1; then
    echo "$v START_FAIL" | tee -a ab-run.log
    tail -5 /tmp/start-$v.log | tee -a ab-run.log
    continue
  fi
  python3 "$BENCH" run "configs/ab-$v.json" --reps 6 2>&1 | tee -a ab-run.log | grep -E 'c1 median|prefill ~|"c1_decode"|"prefill_4096"|"ok"'
done
bash "$ULTRA/stop_ultra.sh" >/dev/null 2>&1
echo "AB done $(date +%H:%M:%S)"
