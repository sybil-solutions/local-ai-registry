#!/usr/bin/env python3
"""needle_test.py TOKENS [MAXTOK] [NEEDLES] - cold needle retrieval against the running server."""
import sys, json
sys.path.insert(0, "<data>/skills/inference-optimisation-skill/skills/inference-optimisation/scripts")
from bench import Server, document

tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
maxtok = int(sys.argv[2]) if len(sys.argv) > 2 else 512
needles = int(sys.argv[3]) if len(sys.argv) > 3 else 3
cfg = {"base_url": "http://127.0.0.1:8082", "model": "qwen4-35b-a3b-ultra",
       "temperature": 0.0, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
srv = Server(cfg)
prompt, codes = document(tokens, seed=tokens + needles, needles=needles)
print(f"codes: {codes}  nominal {tokens}", flush=True)
r = srv.chat(prompt, maxtok, temperature=0.0)
found = sum(c in r["text"] for c in codes)
print(json.dumps({"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 1),
                  "decode": round(r["decode"], 2) if r["decode"] else None,
                  "completion_tokens": r["completion_tokens"], "retrieval": f"{found}/{len(codes)}"}, indent=1))
print("--- response ---")
print(r["text"])
