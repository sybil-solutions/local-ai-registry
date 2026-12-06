#!/usr/bin/env python3
"""followup_test.py TOKENS FRACTION ANSWER_FILE

Second turn on the SAME long document: the conversation is sent as
[user DOC+Q1, assistant ANSWER, user Q2], so the server's resident prompt
(the first request's prompt + its generated answer) is an exact prefix and
only the new tokens prefill.  The document builder is byte-identical to
realistic_test.py (deterministic: sorted files, fixed cuts).
"""
import sys, os, json, time, pathlib, urllib.request

sys.path.insert(0, "<data>/build/src/terminal/tools")
import strata_tokenizer as ST

TOKENS = int(sys.argv[1])
FRACTION = float(sys.argv[2])
ANSWER_FILE = sys.argv[3]
MAXTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 256

TOKDIR = pathlib.Path("<data>/packs/pack-Q8_0/tokenizer")
vocab = json.loads((TOKDIR / "vocab.json").read_text())
_tokens = [None] * len(vocab)
for _t, _i in vocab.items():
    _tokens[_i] = _t
_tcfg = json.loads((TOKDIR / "tokenizer.json").read_text())
tok = ST.Tokenizer(_tokens, (TOKDIR / "merges.txt").read_text().split("\n"),
                   json.loads((TOKDIR / "token_type.json").read_text()),
                   _tcfg.get("pre") or "qwen35", _tcfg.get("special_ids") or None,
                   normalizer=_tcfg.get("normalizer"))

ROOTS = [
    "<data>/build/src/engine/src/q4lite",
    "<data>/build/src/engine/include/strata",
    "<data>/build/src/engine/src/kernels/cuda",
]
if os.environ.get("EXTRA_ROOTS") == "1":
    # enough sources for a >128K-token document: the whole engine/src tree
    ROOTS = ["<data>/build/src/engine/src"] + ROOTS
EXTS = (".cu", ".cuh", ".hpp", ".h", ".cpp", ".c")
FILE_CAP = 60000

files = []
for root in ROOTS:
    for dirpath, _, names in os.walk(root):
        for n in sorted(names):
            if n.endswith(EXTS):
                files.append(os.path.join(dirpath, n))
files = sorted(set(files))   # the parent root overlaps the sub-roots

chunks, total = [], 0
for p in files:
    text = open(p, errors="replace").read()
    rel = p.replace("<data>/", "")
    part = f"\n// ===== FILE {rel} =====\n{text[:FILE_CAP]}\n"
    n = len(tok.encode(part))
    if total + n <= TOKENS:
        chunks.append(part); total += n
        continue
    lo, hi = 0, len(part)
    while hi - lo > 64:
        mid = (lo + hi) // 2
        if total + len(tok.encode(part[:mid])) <= TOKENS:
            lo = mid
        else:
            hi = mid
    part = part[:lo]
    chunks.append(part); total += len(tok.encode(part))
    break
body = "".join(chunks)
cut = int(len(body) * FRACTION)
CODE = "4711"
NOTE = (
    "\n// ===== API NOTE =====\n"
    "// STRATA_Q4_FUSED_LEGACY_TIMEOUT_MS: default " + CODE + " milliseconds.\n"
    "// This is the legacy watchdog default and it is not set anywhere else.\n"
    "// ======================\n"
)
doc = body[:cut] + NOTE + body[cut:]
q1 = (
    "\n\nIn the source dump above there is an API NOTE for the setting "
    "STRATA_Q4_FUSED_LEGACY_TIMEOUT_MS. What is its default value in milliseconds? "
    "Answer with only the number."
)
q2 = "\n\nQuote the entire API NOTE line for STRATA_Q4_FUSED_LEGACY_TIMEOUT_MS verbatim, including the // markers."
answer = open(ANSWER_FILE).read().strip()

messages = [{"role": "user", "content": doc + q1}, {"role": "assistant", "content": answer},
            {"role": "user", "content": q2}]
body_json = {"model": "qwen4-35b-a3b-ultra", "messages": messages, "max_tokens": MAXTOK,
             "stream": True, "stream_options": {"include_usage": True}, "temperature": 0.0,
             "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request("http://127.0.0.1:8082/v1/chat/completions",
                             data=json.dumps(body_json).encode(),
                             headers={"Content-Type": "application/json"})
print(f"answer_chars: {len(answer)}  expect: {CODE}", flush=True)
t0 = time.monotonic(); t_first = None; text = []; usage = {}
with urllib.request.urlopen(req, timeout=180) as r:   # reuse should answer in seconds; no reuse = abort
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            piece = (ch.get("delta") or {}).get("content")
            if piece:
                if t_first is None:
                    t_first = time.monotonic()
                text.append(piece)
text = "".join(text)
ttft = (t_first - t0) if t_first else None
ct = usage.get("completion_tokens") or len(text)
decode = (ct / (time.monotonic() - t_first)) if t_first and ct else None
print(json.dumps({"prompt_tokens": usage.get("prompt_tokens"), "ttft_s": round(ttft, 1) if ttft else None,
                  "decode": round(decode, 2) if decode else None, "completion_tokens": ct,
                  "found": (CODE in text) or ("4711" in text)}, indent=1))
print("--- response ---")
print(text)
