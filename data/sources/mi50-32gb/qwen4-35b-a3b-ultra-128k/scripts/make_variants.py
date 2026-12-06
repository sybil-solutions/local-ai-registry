#!/usr/bin/env python3
"""Generate A/B profiles for the Ultra q4_lite engine (short-context speed tests).

Each variant is a copy of the 128k int8 profile with --max-ctx 32768 (cheap A/B)
plus exactly one change.  The winner is re-tested at 131072 afterwards.
"""
import json, copy

INST = "<home>/.local/share/strata/install"
BASE = f"{INST}/strata-qwen4-35b-a3b-ultra-128k-int8.json"
MTP = "<data>/Ultra/Qwen4-35B-A3B-MTP.strata"
base = json.load(open(BASE))

# name: (arg overrides, env additions, config-key overrides)
variants = {
    "baseline":      ({}, {}, {}),
    "nomtp":         ({}, {}, {"qwen4_mtp_mode": "off"}),
    "fused":         ({}, {"STRATA_Q4_FUSED": "1"}, {}),
    "graph":         ({}, {"STRATA_Q4_GRAPH": "1"}, {}),
    "fused-graph":   ({}, {"STRATA_Q4_FUSED": "1", "STRATA_Q4_GRAPH": "1"}, {}),
    # --spec K only survives if the profile carries --mtp itself (Control otherwise
    # appends its own "--mtp FILE --spec 2" after our flags and 2 wins)
    "spec1":         ({"--mtp": MTP, "--spec": "1"}, {}, {}),
    "spec3":         ({"--mtp": MTP, "--spec": "3"}, {}, {}),
    "chunk2048":     ({"--chunk": "2048"}, {}, {}),
    "chunk4096":     ({"--chunk": "4096"}, {}, {}),
    "k8v4":          ({"--kv": "k8v4"}, {}, {}),
    "q4":            ({"--kv": "q4_0"}, {}, {}),
    "onestream":     ({}, {"STRATA_Q4_ONE_STREAM": "1"}, {}),
    "attn-eager":    ({}, {"STRATA_Q4_ATTN_EAGER": "1"}, {}),
}

def set_arg(args, flag, val):
    if flag in args:
        args[args.index(flag) + 1] = val
    else:
        args += [flag, val]

for name, (arg_over, env_over, cfg_over) in variants.items():
    c = copy.deepcopy(base)
    set_arg(c["args"], "--max-ctx", "32768")
    for k, v in arg_over.items():
        set_arg(c["args"], k, v)
    c["env"] = {**(c.get("env") or {}), **env_over}
    c.update(cfg_over)
    c["log"] = f"<data>/logs/ultra-ab-{name}.log"
    p = f"{INST}/strata-qwen4-35b-a3b-ultra-ab-{name}.json"
    json.dump(c, open(p, "w"), indent=1)
    print(p)
