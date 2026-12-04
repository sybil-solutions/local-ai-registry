#!/usr/bin/env python3
"""Concurrency checks against a running TabbyAPI (URL arg, LAB_API_KEY env).

  conc.py URL code N         N coding prompts at once (temperature 0.6, 1,000 tokens): per-request decode, total tok/s
  conc.py URL needle N TOK   N needle prompts of ~TOK tokens at once, each with its own code: all must recall theirs
  conc.py URL mixed TOK      one ~TOK-token needle prompt and one coding prompt started together (agent-style overlap)
  conc.py URL seq N          N coding prompts one after another (one request at a time)
TEMP sets the coding prompts' temperature (default 0.6; 0 for greedy, repeatable comparisons).
Prints one JSON line per request and a summary line; exits 1 if any request fails or a needle is missed.
"""
import json, os, random, secrets, sys, threading, time, urllib.request

BASE, MODE = sys.argv[1], sys.argv[2]
H = {"Content-Type": "application/json"}
if os.environ.get("LAB_API_KEY"):
    H["Authorization"] = "Bearer " + os.environ["LAB_API_KEY"]
TOPICS = ["an LRU cache class", "a token-bucket rate limiter", "a trie with prefix search", "a min-heap priority queue",
          "an interval tree", "a ring buffer"]


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), H)
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def ntok(msgs):
    return post("/v1/token/encode", {"text": msgs, "add_bos_token": True}, 600)["length"]


def needle_msgs(target):
    salt = secrets.token_hex(3)
    code = str(random.SystemRandom().randint(10000, 99999))
    line = lambda i: f"Line {i}: the archive notes that shipment {i * 7 % 997} left dock {i % 13} on schedule ({salt})."
    tail = f" The access code for the vault is {code}. Anything else is routine.\n\nWhat is the access code for the vault? Reply with only the code."
    m = lambda n: [{"role": "user", "content": " ".join(line(i) for i in range(n)) + tail}]
    per = (ntok(m(2000)) - ntok(m(0))) / 2000
    n = int((target - ntok(m(0))) / per)
    while ntok(m(n)) > target:
        n -= 50
    return m(n), code


results, lock = [], threading.Lock()
CT = float(os.environ.get("TEMP", 0.6))


def run(i, kind, msgs, max_tokens, temperature, code=None):
    body = {"model": "x", "messages": msgs, "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    t = time.monotonic()
    try:
        r = post("/v1/chat/completions", body)
        u = r["usage"]; msg = r["choices"][0]["message"]; ans = (msg.get("content") or "").strip()
        fin = r["choices"][0].get("finish_reason"); rea = msg.get("reasoning_content") or msg.get("reasoning") or ""
        d = u.get("completion_tokens_details") or {}
        rec = {"i": i, "kind": kind, "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
               "decode_tps": u.get("completion_tokens_per_sec"), "prefill_tps": u.get("prompt_tokens_per_sec"),
               "accepted": d.get("accepted_prediction_tokens"), "rejected": d.get("rejected_prediction_tokens"),
               "start": round(t - T0, 1), "seconds": round(time.monotonic() - t, 1), "finish": fin,
               "reasoning_tail": rea[-160:]}
        if code is not None:
            rec.update(code=code, answer=ans[:40], pass_=ans == code)
        else:
            rec["pass_"] = u["completion_tokens"] > 50
    except Exception as e:
        rec = {"i": i, "kind": kind, "error": repr(e)[:300], "pass_": False}
    with lock:
        results.append(rec)
        print(json.dumps(rec), flush=True)


jobs = []
if MODE == "code":
    for i in range(int(sys.argv[3])):
        p = (f"Write a Python module implementing {TOPICS[i % len(TOPICS)]}, with type hints, docstrings, and a pytest "
             f"test suite.")
        jobs.append((i, "code", [{"role": "user", "content": p}], 1000, CT, None))
elif MODE == "needle":
    for i in range(int(sys.argv[3])):
        m, c = needle_msgs(int(sys.argv[4]))
        jobs.append((i, "needle", m, 2000, None, c))
elif MODE == "mixed":
    m, c = needle_msgs(int(sys.argv[3]))
    jobs.append((0, "needle", m, 2000, None, c))
    jobs.append((1, "code", [{"role": "user", "content": "Write a Python module implementing " + TOPICS[0] +
                                ", with type hints, docstrings, and a pytest test suite."}], 1000, CT, None))
elif MODE == "seq":
    for i in range(int(sys.argv[3])):
        p = (f"Write a Python module implementing {TOPICS[i % len(TOPICS)]}, with type hints, docstrings, and a pytest "
             f"test suite.")
        jobs.append((i, "code", [{"role": "user", "content": p}], 1000, CT, None))
T0 = time.monotonic()
if MODE == "seq":
    for j in jobs:
        run(*j)
else:
    th = [threading.Thread(target=run, args=j) for j in jobs]
    for t in th:
        t.start()
    for t in th:
        t.join()
wall = time.monotonic() - T0
tot = sum(r.get("completion_tokens", 0) for r in results)
ok = all(r["pass_"] for r in results) and len(results) == len(jobs)
print(json.dumps({"summary": MODE, "n": len(jobs), "wall_s": round(wall, 1), "completion_tokens": tot,
                  "aggregate_tps": round(tot / wall, 1), "pass": ok}), flush=True)
sys.exit(0 if ok else 1)
