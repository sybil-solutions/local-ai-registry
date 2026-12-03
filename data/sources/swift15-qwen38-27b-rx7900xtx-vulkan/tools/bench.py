#!/usr/bin/env python3
"""Replay the lab's context prompt and a streamed decode against the pinned image, and report
prefill, decode and the device's VRAM peak.

    RUNNER=docker TAG=base MODELS=~/models ROOTFS=... tools/bench.py
    RUNNER=docker TAG=kv-q8 MODELS=~/models ROOTFS=... tools/bench.py --cache-type-k q8_0 --cache-type-v q8_0

The server is started by tools/run-docker.sh (or tools/run-container.sh) with the launch's own
arguments; the extra arguments given on the command line are appended last, so they override
the launch's flags.
"""
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = os.environ.get("TAG", "run")
CTX = int(os.environ.get("CTX", "131072"))
PORT = int(os.environ.get("PORT", "8080"))
RUNNER = os.environ.get("RUNNER", "docker")
LAUNCH = os.path.abspath(os.environ["LAUNCH"])
MODELS = os.path.abspath(os.environ["MODELS"])
ROOTFS = os.path.abspath(os.environ.get("ROOTFS", ""))
MODEL = os.environ.get("MODEL", "/models/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf")

VRAM_DEV = os.environ.get("VRAM_DEV", "")
if not VRAM_DEV:
    best = 0
    for d in os.listdir("/sys/class/drm"):
        p = f"/sys/class/drm/{d}/device/mem_info_vram_total"
        if os.path.exists(p):
            t = int(open(p).read())
            if t > best:
                best, VRAM_DEV = t, f"/sys/class/drm/{d}/device"


def vram_used():
    try:
        return int(open(VRAM_DEV + "/mem_info_vram_used").read())
    except Exception:
        return 0


def vram_total():
    try:
        return int(open(VRAM_DEV + "/mem_info_vram_total").read())
    except Exception:
        return 0


os.makedirs(f"{HERE}/logs", exist_ok=True)
log = open(f"{HERE}/logs/server-{TAG}.log", "w")
base = vram_used()
peak = [base]
stop = [False]


def watch():
    while not stop[0]:
        peak[0] = max(peak[0], vram_used())
        time.sleep(0.2)


threading.Thread(target=watch, daemon=True).start()

extra = sys.argv[1:]
runner = f"{HERE}/run-docker.sh" if RUNNER == "docker" else f"{HERE}/run-container.sh"
cmd = ([runner, LAUNCH, MODELS, f"{HERE}/logs/server-{TAG}.log", str(PORT)] + extra) if RUNNER == "docker" \
    else ([runner, LAUNCH, MODELS, ROOTFS, f"{HERE}/logs/server-{TAG}.log", str(PORT)] + extra)
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def post(path, body, timeout=3600):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}" + path, json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


try:
    for _ in range(900):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except Exception:
            # the runner starts the server and returns; only a failure of both is an error
            if p.poll() is not None and not _ % 10:
                print(f"[{TAG}] the runner exited ({p.returncode}); the server is still starting", flush=True)
            time.sleep(1)
    idle = vram_used()
    print(f"[{TAG}] loaded: device VRAM {idle/2**20:.0f} MiB of {vram_total()/2**20:.0f} MiB "
          f"(desktop before {base/2**20:.0f} MiB)", flush=True)
    if not os.environ.get("SKIPCTX"):
        salt = secrets.token_hex(3)
        target = int(CTX * 0.85)
        filler = " ".join(f"Line {i}: the archive notes that shipment {i * 7 % 997} left dock {i % 13} "
                          f"on schedule ({salt})." for i in range(target // 26))
        prompt = filler + " The access code for the vault is 58213. Anything else is routine.\n\n" \
                          "What is the access code for the vault? Reply with only the code."
        t = time.monotonic()
        r = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": prompt}]})
        secs = time.monotonic() - t
        tm = r.get("timings", {})
        u = r["usage"]
        print(f"[{TAG}] ctx-gate: {u['prompt_tokens']} tok in {secs:.1f}s -> {u['prompt_tokens']/secs:.0f} tok/s "
              f"whole-request (server prefill {tm.get('prompt_per_second', 0):.0f}); "
              f"answer={r['choices'][0]['message'].get('content','')[:40]!r}", flush=True)
    code = ("Write a Python module implementing an LRU cache class with get/put, O(1) operations using a dict "
            "and a doubly linked list, type hints, docstrings, and a full pytest test suite covering eviction order, "
            "updates, and capacity 1.")
    prompts = ["Write a detailed 600-word story about a lighthouse keeper."]
    if os.environ.get("DECODE"):
        prompts.append(code)
    for prompt in prompts:
        t = time.monotonic()
        r = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": prompt}]})
        tm = r["timings"]
        print(f"[{TAG}] decode[{prompt[:5]}] {tm['predicted_per_second']:.1f} tok/s over {tm['predicted_n']} tok "
              f"in {time.monotonic()-t:.1f}s; draft {tm.get('draft_n', 0)} accepted {tm.get('draft_n_accepted', 0)}",
              flush=True)
    print(f"[{TAG}] device VRAM peak {peak[0]/2**20:.0f} MiB; server own peak {(peak[0]-base)/2**20:.0f} MiB", flush=True)
finally:
    stop[0] = True
    if RUNNER == "docker":
        subprocess.run(["newgrp", "docker", "-c", "docker rm -f local-ai-llamacpp-vulkan-swift-15-qwen38-27b-iq3-s-mtp-128k-rx-7900-xtx"],
                       capture_output=True)
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        p.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
