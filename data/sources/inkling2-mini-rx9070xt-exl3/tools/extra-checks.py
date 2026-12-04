#!/usr/bin/env python3
"""Checks run-exl3.sh adds after lab.py's gates, against the running server (URL, LAB_API_KEY). Prints one JSON line
per check; exits non-zero if a request fails or a check doesn't pass.

  code    a coding prompt (the same one the llama.cpp evidence used), up to 2,000 tokens at temperature 0.6: decode speed
          and how many drafted tokens were accepted
  image0  the 1920x1080 test card once at temperature 0 (recorded, not gating: the gating image checks are
          vision-check.py's, at temperature 0.6)
  long    (with LONG=1) a prompt sized with the server's own tokenizer to LONG_TOKENS (default 125,000) chat tokens, near
          the 130,816-token request limit: the lab's context filler with a fresh random 5-digit code at the end. Passes
          when the server reports at least LONG_MIN (default 120,000) prompt tokens and the answer, stripped of
          surrounding whitespace, is exactly the code. The request sets no temperature, so TabbyAPI's default applies.
          run-exl3.sh always sets LONG=1 and refuses LONG_TOKENS and LONG_MIN.
"""
import base64, json, os, random, re, secrets, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8096"
HEADERS = {"Content-Type": "application/json"}
if os.environ.get("LAB_API_KEY"):
    HEADERS["Authorization"] = "Bearer " + os.environ["LAB_API_KEY"]
CODE = ("Write a Python module implementing an LRU cache class with get/put, O(1) operations using a dict and a doubly "
        "linked list, type hints, docstrings, and a full pytest test suite covering eviction order, updates, and capacity 1.")
HERE = os.path.dirname(os.path.abspath(__file__))


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), HEADERS)
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def chat(messages, max_tokens, temperature=None):
    body = {"model": "inkling-2-mini", "messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    t = time.monotonic()
    r = post("/v1/chat/completions", body)
    return r, time.monotonic() - t


def chat_tokens(messages):
    r = post("/v1/token/encode", {"text": messages, "add_bos_token": True}, timeout=600)
    return r["length"]


ok = True
r, secs = chat([{"role": "user", "content": CODE}], 2000, 0.6)
u = r["usage"]; d = u.get("completion_tokens_details") or {}
print(json.dumps({"check": "code", "completion_tokens": u["completion_tokens"], "decode_tps": u.get("completion_tokens_per_sec"),
                  "draft_accepted": d.get("accepted_prediction_tokens"), "draft_rejected": d.get("rejected_prediction_tokens"),
                  "seconds": round(secs, 1)}), flush=True)

img = base64.b64encode(open(os.path.join(HERE, "vision", "test-card-1080p.png"), "rb").read()).decode()
r, secs = chat([{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
    {"type": "text", "text": "What number is written in this image, and what two coloured shapes are there? Answer in one line."}]}],
    2048, 0.0)
ans = r["choices"][0]["message"].get("content") or ""
print(json.dumps({"check": "image0", "temperature": 0.0, "answer": ans, "number_right": bool(re.search(r"(?<!\d)4729(?!\d)", ans)),
                  "seconds": round(secs, 1)}), flush=True)

if os.environ.get("LONG"):
    target = int(os.environ.get("LONG_TOKENS", "125000")); minimum = int(os.environ.get("LONG_MIN", "120000"))
    salt = secrets.token_hex(3)
    code = str(random.SystemRandom().randint(10000, 99999))
    line = lambda i: f"Line {i}: the archive notes that shipment {i * 7 % 997} left dock {i % 13} on schedule ({salt})."
    tail = f" The access code for the vault is {code}. Anything else is routine.\n\nWhat is the access code for the vault? Reply with only the code."
    msgs = lambda n: [{"role": "user", "content": " ".join(line(i) for i in range(n)) + tail}]
    try:
        n = 4000
        per_line = (chat_tokens(msgs(n)) - chat_tokens(msgs(0))) / n
        n = int((target - chat_tokens(msgs(0))) / per_line)
        while chat_tokens(msgs(n)) > target:
            n -= 50
        measured = chat_tokens(msgs(n))
        r, secs = chat(msgs(n), 2000)
        u = r["usage"]; ans = (r["choices"][0]["message"].get("content") or "").strip()
        passed = u["prompt_tokens"] >= minimum and ans == code
        print(json.dumps({"check": "long", "lines": n, "encoded_tokens": measured, "prompt_tokens": u["prompt_tokens"],
                          "server_prefill_tps": u.get("prompt_tokens_per_sec"), "seconds": round(secs, 1),
                          "code": code, "answer": ans[:40], "pass": passed}), flush=True)
        ok = ok and passed
    except Exception as e:
        print(json.dumps({"check": "long", "error": repr(e)[:300], "pass": False}), flush=True)
        ok = False
sys.exit(0 if ok else 1)
