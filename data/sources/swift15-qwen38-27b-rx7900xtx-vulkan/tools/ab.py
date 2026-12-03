#!/usr/bin/env python3
"""A controlled decode A/B for the tuning table.

The acceptance gates sample at the model's default temperature, so every answer has a
different length and the rate moves with it. This tool removes that confound: temperature 0,
a fixed number of tokens, the same prompts for every configuration, several server starts so
the spread across starts is visible too.

    tools/ab.py --launch <launch.json> --models <dir> --rootfs <dir> --tag base \
                --starts 3 --samples 3 --n-predict 512 --out results.json

It is a diagnostic, not a gate: nothing here changes what the lab records.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = {
    "story": "Write a detailed 600-word story about a lighthouse keeper.",
    "code": ("Write a Python module implementing an LRU cache class with get/put, O(1) operations "
             "using a dict and a doubly linked list, type hints, docstrings."),
}


def post(port, path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def wait_health(port, proc, log, secs=900):
    for i in range(secs):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return
        except Exception:
            if proc.poll() is not None and i % 10 == 0:
                print(f"  runner exited ({proc.returncode}), server still starting", flush=True)
            time.sleep(1)
    raise SystemExit(f"no /health after {secs}s; see {log}")


def vram_dev():
    best = (0, "")
    for d in os.listdir("/sys/class/drm"):
        p = f"/sys/class/drm/{d}/device/mem_info_vram_total"
        if os.path.exists(p):
            t = int(open(p).read())
            if t > best[0]:
                best = (t, f"/sys/class/drm/{d}/device")
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--rootfs", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--runner", default="docker", choices=["docker", "container"])
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--starts", type=int, default=3, help="how often the server is started")
    ap.add_argument("--samples", type=int, default=3, help="requests per prompt per start")
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model = json.load(open(a.launch))["args"]
    model = model[model.index("-m") + 1] if "-m" in model else "/models/unknown.gguf"
    dev = vram_dev()

    def quiet_target(secs=90):
        for _ in range(secs):
            used = int(open(dev + "/mem_info_vram_used").read())
            if used < 2 * 2**30:
                return used
            time.sleep(2)
        return int(open(dev + "/mem_info_vram_used").read())

    start_vram = quiet_target()

    rates = {k: [] for k in PROMPTS}
    per_start = []
    for s in range(a.starts):
        log = os.path.join(HERE, "logs", f"ab-{a.tag}-{s}.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        cmd = ([f"{HERE}/run-docker.sh", a.launch, a.models, log, str(a.port)] if a.runner == "docker"
               else [f"{HERE}/run-container.sh", a.launch, a.models, a.rootfs, log, str(a.port)])
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_health(a.port, proc, log)
            time.sleep(3)
            # a full-length warm-up, not recorded: the first long generation of a fresh
            # server pays for graph capture and cache growth, and would bias the first sample
            post(a.port, "/v1/chat/completions",
                 {"model": model, "messages": [{"role": "user", "content": "Count upward slowly."}],
                  "max_tokens": a.n_predict, "temperature": 0}, timeout=900)
            row = {}
            for name, prompt in PROMPTS.items():
                vals = []
                for _ in range(a.samples):
                    r = post(a.port, "/v1/chat/completions",
                             {"model": model, "messages": [{"role": "user", "content": prompt}],
                              "max_tokens": a.n_predict, "temperature": 0})
                    tm = r.get("timings") or {}
                    vals.append(round(tm.get("predicted_per_second", 0), 2))
                rates[name] += vals
                row[name] = round(statistics.median(vals), 2)
                print(f"[{a.tag}] start {s} {name}: median {row[name]:.1f} tok/s {vals}", flush=True)
            per_start.append(row)
        finally:
            subprocess.run(["newgrp", "docker", "-c", "docker rm -f $(docker ps -aq)"],
                           capture_output=True)
            try:
                proc.wait(timeout=30)
            except Exception:
                pass
            time.sleep(5)

    end_vram = int(open(dev + "/mem_info_vram_used").read())
    out = {"tag": a.tag, "launch": os.path.basename(a.launch), "starts": a.starts,
           "samples_per_prompt": a.starts * a.samples, "n_predict": a.n_predict, "temperature": 0,
           "per_start": per_start,
           "rates": {k: {"median": round(statistics.median(v), 2), "min": min(v), "max": max(v),
                         "n": len(v), "all": v} for k, v in rates.items()},
           "server_vram_mib_after_load": round((end_vram - start_vram) / 2**20)}
    json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out["rates"].items():
        print(f"[{a.tag}] {k}: median {v['median']:.1f} tok/s (min {v['min']:.1f}, max {v['max']:.1f}, n={v['n']})", flush=True)
    print(f"[{a.tag}] server VRAM after load: {out['server_vram_mib_after_load']} MiB -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
