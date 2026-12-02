#!/usr/bin/env python3
"""Start serve.sh with the env given, replay the lab's context gate prompt (~85% of ctx, unique filler) and a
streamed decode, print prefill/decode and peak VRAM. Usage: TAG=x UB=1024 ... bench.py"""
import json, os, signal, subprocess, sys, threading, time, urllib.request, secrets
HERE = os.path.dirname(os.path.abspath(__file__))
tag = os.environ.get("TAG", "run")
ctx = int(os.environ.get("CTX", "131072"))
log = open(f"{HERE}/logs/server-{tag}.log", "w")
base = int(open("/sys/class/drm/card1/device/mem_info_vram_used").read())
p = subprocess.Popen([f"{HERE}/serve.sh"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
VRAM = "/sys/class/drm/card1/device/mem_info_vram_used"
peak = [0]; stop = [False]
def watch():
    while not stop[0]:
        try: peak[0] = max(peak[0], int(open(VRAM).read()))
        except Exception: pass
        time.sleep(0.2)
threading.Thread(target=watch, daemon=True).start()
def post(path, body, timeout=3600):
    r = urllib.request.Request("http://127.0.0.1:18080" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
try:
    for _ in range(600):
        if p.poll() is not None: sys.exit(f"server exited {p.returncode}; see logs/server-{tag}.log")
        try:
            urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=2); break
        except Exception: time.sleep(1)
    idle = int(open(VRAM).read())
    if os.environ.get("SKIPCTX"): raise StopIteration
    salt = secrets.token_hex(3)
    target = int(ctx * 0.85)
    filler = " ".join(f"Line {i}: the archive notes that shipment {i * 7 % 997} left dock {i % 13} on schedule ({salt})." for i in range(target // 26))
    prompt = filler + " The access code for the vault is 58213. Anything else is routine.\n\nWhat is the access code for the vault? Reply with only the code."
    t = time.monotonic()
    r = post("/v1/chat/completions", {"model": "inkling-2-mini", "messages": [{"role": "user", "content": prompt}], "max_tokens": 4096})
    secs = time.monotonic() - t
    tm = r.get("timings", {}); u = r["usage"]
    print(f"[{tag}] ctx-gate: {u['prompt_tokens']} tok in {secs:.1f}s -> {u['prompt_tokens']/secs:.0f} tok/s whole-request "
          f"(server prefill {tm.get('prompt_per_second', 0):.0f}); answer={r['choices'][0]['message'].get('content','')[:40]!r}")
    pass
except StopIteration:
    pass
try:
    CODE = "Write a Python module implementing an LRU cache class with get/put, O(1) operations using a dict and a doubly linked list, type hints, docstrings, and a full pytest test suite covering eviction order, updates, and capacity 1."
    for prompt in ([os.environ["DPROMPT"]] if os.environ.get("DPROMPT") else ["Write a detailed 600-word story about a lighthouse keeper.", CODE]):
        r = post("/v1/chat/completions", {"model": "inkling-2-mini", "messages": [{"role": "user", "content": prompt}], "max_tokens": 2000})
        tm = r["timings"]
        print(f"[{tag}] decode[{prompt[:5]}] {tm['predicted_per_second']:.1f} tok/s over {tm['predicted_n']} tok; draft {tm.get('draft_n',0)} acc {tm.get('draft_n_accepted',0)}")
    if os.environ.get("IMGCHECK"):
        for img in ("test-card.png", "test-card-1080p.png"):
            out = subprocess.run([sys.executable, f"{HERE}/vision/vision-check.py"], env={**os.environ, "IMG": img}, capture_output=True, text=True).stdout.strip()
            print(f"[{tag}] image {img}: {out}")
    print(f"[{tag}] VRAM idle-after-load {idle/2**30:.2f} GiB, peak {peak[0]/2**30:.2f} GiB; desktop before {base/2**20:.0f} MiB, server own peak {(peak[0]-base)/2**20:.0f} MiB")
finally:
    stop[0] = True
    try: os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError: pass
    p.wait(timeout=60)
