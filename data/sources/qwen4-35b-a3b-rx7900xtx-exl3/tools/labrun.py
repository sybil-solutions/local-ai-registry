#!/usr/bin/env python3
"""Run lab.py try for each launch id against the clean TabbyAPI install (serialized on the GPU lock)."""
import fcntl, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
W = Path(__file__).resolve().parent; reg = W.parent / "registry"; TD = W / "clean/tabbyAPI"
lock = open("/tmp/inference-hillclimb.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
for lid in sys.argv[1:]:
    p = json.loads((reg / "registry/launches" / (lid + ".json")).read_text())
    (TD / "config.yml").write_text(p["config"]["text"])
    mw = subprocess.Popen([str(W / "memwatch-amd.sh"), str(W / f"logs/{lid}.memwatch.csv")], start_new_session=True); time.sleep(5)
    log = open(W / f"logs/{lid}.lab-server.log", "w")
    s = subprocess.Popen(p["command"], cwd=TD, env=os.environ | p["env"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=())
    try:
        ok = False
        for _ in range(300):
            if s.poll() is not None: break
            try: urllib.request.urlopen("http://127.0.0.1:5000/v1/models", timeout=2); ok = True; break
            except OSError: time.sleep(2)
        print(lid, "up", ok, flush=True)
        if ok:
            w = p["weights"][0]
            rc = subprocess.run(["python3", "lab/lab.py", "try", f"{w['repo']}@{w['revision']}", "--model", "qwen4-35b-a3b", "--engine", lid,
                                 "--card", "rx-7900-xtx-24gb", "--on", "endpoint", "--endpoint", "http://127.0.0.1:5000", "--gpu", "AMD Radeon RX 7900 XTX"],
                                cwd=reg, timeout=7200).returncode
            print(lid, "lab rc", rc, flush=True)
    finally:
        os.killpg(s.pid, 15)
        try: s.wait(60)
        except Exception: os.killpg(s.pid, 9)
        time.sleep(5); os.killpg(mw.pid, 15); time.sleep(3)
