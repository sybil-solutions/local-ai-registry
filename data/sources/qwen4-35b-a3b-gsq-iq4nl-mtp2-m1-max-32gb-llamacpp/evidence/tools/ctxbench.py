#!/usr/bin/env python3
"""Same-prompt engine comparison at fixed context lengths (standard library only).

  python3 -I ctxbench.py <label> <base_url> <model> <out.jsonl> [--reps 3] [--max-tokens 512] [--lengths 0,8192,25000,64000]

For each target length L, builds one deterministic filler document of about L tokens with a hidden 5-digit code
(seed = L, identical for every engine), asks a fixed question about it, and streams a capped answer at temperature
0.0 with thinking off, so every engine decodes the same kind of text for the same number of tokens. L = 0 is the
short case: a fixed coding prompt with no document. Each length runs --reps times with a unique prefix on every
request so no engine reuses a prompt cache. Records server-reported prompt/completion tokens, TTFT, prefill
(prompt tokens / TTFT), decode ((completion - 1) / (end - first token)) and whether the answer contains the code.
"""
import json, random, sys, time, urllib.request

WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()
SHORT = "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests."
QUESTION = ("Somewhere in the document above is a line 'The vault code is NNNNN.' Reply with the vault code first, "
            "then write a Python function that checks whether a string is a valid 5-digit code, with tests.")


def document(L, seed):
    rng = random.Random(seed)
    code = f"{rng.randint(10000, 99999)}"
    n_words = int(L * 0.75)  # ~1.33 tokens per filler word with these tokenizers; the server reports the real count
    words = [rng.choice(WORDS) for _ in range(n_words)]
    pos = rng.randint(n_words // 4, 3 * n_words // 4) if n_words else 0
    lines = [" ".join(words[i:i + 15]) + "." for i in range(0, pos, 15)]
    lines.append(f"The vault code is {code}.")
    lines += [" ".join(words[i:i + 15]) + "." for i in range(pos, n_words, 15)]
    return "\n".join(lines), code


def chat(base, model, prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.0, "top_p": 1.0, "presence_penalty": 0.0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "ignore_eos": True}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None; text = []; usage = {}; timings = None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    first = first or time.monotonic()
                    text.append(piece)
    end = time.monotonic()
    first = first or end
    ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
    return {"ttft_s": round(first - t0, 3), "prompt_tokens": pt, "completion_tokens": ct,
            "prefill": round(pt / (first - t0), 1) if pt else None,
            "decode": round((ct - 1) / (end - first), 2) if ct and ct > 1 and end > first else None,
            "text": "".join(text), "timings": timings}


def main():
    label, base, model, out = sys.argv[1:5]
    opt = dict(zip(sys.argv[5::2], sys.argv[6::2]))
    reps, max_tokens = int(opt.get("--reps", 3)), int(opt.get("--max-tokens", 512))
    lengths = [int(x) for x in opt.get("--lengths", "0,8192,25000,64000").split(",")]
    chat(base, model, "Say hello.", 16)  # warm-up, not recorded
    with open(out, "a") as fh:
        for L in lengths:
            doc, code = document(L, seed=L) if L else ("", None)
            for i in range(reps):
                tag = f"[request {label}-{L}-{i}-{time.time_ns()}]\n"
                prompt = tag + (SHORT if not L else doc + "\n\n" + QUESTION)
                r = chat(base, model, prompt, max_tokens)
                r.update(label=label, target=L, rep=i, correct=(code in r["text"]) if code else None)
                fh.write(json.dumps({k: v for k, v in r.items() if k != "text"} | {"head": r["text"][:300]}) + "\n")
                fh.flush()
                print(label, L, i, r["prompt_tokens"], "tok prompt", r["ttft_s"], "s ttft", r["prefill"], "pp",
                      r["decode"], "tg", r["completion_tokens"], "out", "correct" if r["correct"] else r["correct"],
                      flush=True)


if __name__ == "__main__":
    main()
