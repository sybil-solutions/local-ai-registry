#!/usr/bin/env python3
"""realistic_test.py TOKENS FRACTION [MAXTOK] [THINK]

Cold long-context test with REAL code instead of random words.  The document is
built from the engine sources in this tree; a unique "API note" is inserted at
FRACTION of the document and the question names the setting, so the indexer has
the semantic cue it gets in real work (unlike the random-word needle test).

  realistic_test.py 112000 0.5          # one note at mid-depth, thinking off
  realistic_test.py 112000 0.5 512 1    # same, thinking on
"""
import sys, os, json, pathlib

sys.path.insert(0, "<data>/skills/inference-optimisation-skill/skills/inference-optimisation/scripts")
sys.path.insert(0, "<data>/build/src/terminal/tools")
from bench import Server
import strata_tokenizer as ST

TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 112000
FRACTION = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
MAXTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 512
THINK = bool(int(sys.argv[4])) if len(sys.argv) > 4 else False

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
FILE_CAP = 60000  # chars per file: enough of each file to be real code, many files for diversity

files = []
for root in ROOTS:
    for dirpath, _, names in os.walk(root):
        for n in sorted(names):
            if n.endswith(EXTS):
                files.append(os.path.join(dirpath, n))
files = sorted(set(files))   # the parent root overlaps the sub-roots

chunks, total = [], 0
for p in files:
    try:
        text = open(p, errors="replace").read()
    except OSError:
        continue
    rel = p.replace("<data>/", "")
    part = f"\n// ===== FILE {rel} =====\n{text[:FILE_CAP]}\n"
    n = len(tok.encode(part))
    if total + n <= TOKENS:
        chunks.append(part)
        total += n
        continue
    # partial file: binary-search the char cut that lands on the token target
    lo, hi = 0, len(part)
    while hi - lo > 64:
        mid = (lo + hi) // 2
        if total + len(tok.encode(part[:mid])) <= TOKENS:
            lo = mid
        else:
            hi = mid
    part = part[:lo]
    chunks.append(part)
    total += len(tok.encode(part))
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
if os.environ.get("LONG") == "1":
    # combined validation: the factual answer first (the gate), then a long
    # generation so the same cold request also measures decode at this depth.
    question = (
        "\n\nIn the source dump above there is an API NOTE for the setting "
        "STRATA_Q4_FUSED_LEGACY_TIMEOUT_MS. What is its default value in milliseconds? "
        "Put the number alone on the first line, then explain in about 400 words how "
        "you located this note inside such a large document."
    )
else:
    question = (
        "\n\nIn the source dump above there is an API NOTE for the setting "
        "STRATA_Q4_FUSED_LEGACY_TIMEOUT_MS. What is its default value in milliseconds? "
        "Answer with only the number."
    )
prompt = doc + question

info = (f"chars: {len(prompt)}  files: {len(chunks)}  local_tokens: {len(tok.encode(prompt))}  "
        f"fraction: {FRACTION}  thinking: {THINK}  expect: {CODE}")
print(info, flush=True)
if os.environ.get("DRY") == "1":
    sys.exit(0)

cfg = {"base_url": "http://127.0.0.1:8082", "model": "qwen4-35b-a3b-ultra", "temperature": 0.0,
       "extra_body": {"chat_template_kwargs": {"enable_thinking": THINK}}}
srv = Server(cfg)
r = srv.chat(prompt, MAXTOK, temperature=0.0)
print(json.dumps({"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 1),
                  "decode": round(r["decode"], 2) if r["decode"] else None,
                  "completion_tokens": r["completion_tokens"],
                  "found": (CODE in r["text"]) or ("4711" in r["text"])}, indent=1))
print("--- response ---")
print(r["text"])
