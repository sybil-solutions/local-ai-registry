#!/usr/bin/env python3
"""Summarize the ultra-ab-* runs in ledger.jsonl as a table with deltas vs baseline."""
import json, sys

path = sys.argv[1] if len(sys.argv) > 1 else "ledger.jsonl"
rows = {}
for line in open(path):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    if not r.get("name", "").startswith("ultra-ab-"):
        continue
    rows[r["name"].replace("ultra-ab-", "")] = r

base = rows.get("baseline", {}).get("c1_decode")
print(f"{'variant':14s} {'c1':>7s} {'Δc1':>7s} {'prefill':>8s} {'Δpre':>7s}  flags")
for k, r in rows.items():
    c1 = r.get("c1_decode")
    pre = r.get("prefill_4096")
    d1 = f"{c1 - base:+.2f}" if (c1 is not None and base) else "-"
    dp = f"{pre - rows['baseline']['prefill_4096']:+.1f}" if (pre is not None and rows.get("baseline", {}).get("prefill_4096")) else "-"
    print(f"{k:14s} {c1 if c1 is not None else '-':>7} {d1:>7s} {pre if pre is not None else '-':>8} {dp:>7s}  {r.get('flags') or ''}")
