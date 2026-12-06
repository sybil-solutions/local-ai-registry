#!/usr/bin/env python3
"""Medians per leg and length, MTP acceptance from llama-server timings, and memory/I-O deltas.
  python3 -I summary.py RESULTS_DIR LABEL [LABEL ...]
"""
import json, os, statistics as st, sys

d = sys.argv[1]
for label in sys.argv[2:]:
    rows = [json.loads(l) for l in open(os.path.join(d, label + ".jsonl"))]
    print("==", label)
    for L in sorted({r["target"] for r in rows}):
        rs = [r for r in rows if r["target"] == L]
        dec = [r["decode"] for r in rs]
        acc = [t["draft_n_accepted"] / t["draft_n"] for t in (r.get("timings") or {} for r in rs) if t.get("draft_n")]
        line = (f'{L:>7} pt={rs[0]["prompt_tokens"]:>6} decode={st.median(dec):5.1f} {dec} '
                f'prefill={st.median(r["prefill"] for r in rs):6.1f} ttft={st.median(r["ttft_s"] for r in rs):6.1f} '
                f'out={[r["completion_tokens"] for r in rs]} correct={[r["correct"] for r in rs]}')
        if acc:
            line += f" accept={st.median(acc):.3f} {[round(a, 3) for a in acc]}"
        print(line)
    mw = [json.loads(l) for l in open(os.path.join(d, label + ".memwatch.jsonl"))]
    ru = [json.loads(l) for l in open(os.path.join(d, label + ".rusage.jsonl"))]
    b, a = ru[0], ru[-1]
    print(f'  peak sys={max(m["sys_gib"] for m in mw)} GiB  peak server footprint={max(m["server_footprint_gib"] for m in mw)} GiB'
          f' (+ model mapping {a["model_resident_mib"] / 1024:.1f} GiB resident)'
          f'  swap start/max/end={mw[0]["swap_used_mib"]:.0f}/{max(m["swap_used_mib"] for m in mw):.0f}/{mw[-1]["swap_used_mib"]:.0f} MiB')
    print(f'  server page-ins +{a["pageins"] - b["pageins"]} ({(a["pageins"] - b["pageins"]) * 16384 / 1e9:.2f} GB)'
          f'  disk read +{(a["diskio_bytesread"] - b["diskio_bytesread"]) / 1e9:.2f} GB'
          f'  n-gram resident {b["ngram_resident_mib"]:.0f} -> {a["ngram_resident_mib"]:.0f} MiB')
