#!/usr/bin/env python3
"""Same-prompt quality check for two local OpenAI-compatible servers (standard library only).

  python3 -I quality.py ask <label> <base_url> <model> <sampling-json> <out.jsonl>
  python3 -I quality.py score <out.jsonl>

ask: sends each prompt once (non-streamed), keeps the answer, reasoning, token counts and wall time.
score: checks every answer against an expected result. Code answers run in a fresh temporary directory with
python3 -I and a 20 s timeout, against tests the model never saw.
"""
import json, os, re, subprocess, sys, tempfile, time, urllib.request

PROMPTS = [
    {"id": "intervals", "kind": "code", "prompt":
     "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] integer pairs (in any "
     "order, possibly overlapping or touching) and returns the merged list sorted by start. Intervals that touch, "
     "like [1, 3] and [3, 5], merge. Return only the code in one ```python block.",
     "test": """
assert merge_intervals([]) == []
assert merge_intervals([[1, 3]]) == [[1, 3]]
assert [list(x) for x in merge_intervals([[8, 10], [1, 3], [2, 6], [15, 18]])] == [[1, 6], [8, 10], [15, 18]]
assert [list(x) for x in merge_intervals([[1, 3], [3, 5]])] == [[1, 5]]
assert [list(x) for x in merge_intervals([[1, 10], [2, 3], [4, 5]])] == [[1, 10]]
assert [list(x) for x in merge_intervals([[5, 6], [1, 2], [2, 4]])] == [[1, 4], [5, 6]]
print("PASS")
"""},
    {"id": "bugfix", "kind": "code", "prompt":
     "This Python function should return the index of the first element >= target in a sorted list (len(xs) if "
     "none), but it has bugs. Fix it and return only the corrected function in one ```python block.\n\n"
     "```python\ndef lower_bound(xs, target):\n    lo, hi = 0, len(xs) - 1\n    while lo < hi:\n"
     "        mid = (lo + hi) // 2\n        if xs[mid] <= target:\n            lo = mid + 1\n        else:\n"
     "            hi = mid\n    return lo\n```",
     "test": """
import bisect, random
random.seed(1)
for _ in range(3000):
    xs = sorted(random.randint(0, 20) for _ in range(random.randint(0, 12)))
    t = random.randint(-2, 22)
    assert lower_bound(xs, t) == bisect.bisect_left(xs, t), (xs, t, lower_bound(xs, t))
print("PASS")
"""},
    {"id": "sql", "kind": "sql", "prompt":
     "SQLite schema: customers(id INTEGER PRIMARY KEY, name TEXT); orders(id INTEGER PRIMARY KEY, customer_id "
     "INTEGER, total REAL, created TEXT /* 'YYYY-MM-DD' */). Write one SQL query that returns name and the sum of "
     "totals for each customer whose orders in 2026 sum to more than 100, highest sum first. Columns: name, "
     "spent. Return only the query in one ```sql block.",
     "setup": """
CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, total REAL, created TEXT);
INSERT INTO customers VALUES (1,'Ana'),(2,'Bo'),(3,'Cy'),(4,'Di');
INSERT INTO orders VALUES (1,1,60,'2026-01-05'),(2,1,50,'2026-07-01'),(3,2,500,'2025-12-31'),(4,2,20,'2026-02-02'),
 (5,3,101,'2026-03-03'),(6,4,40,'2026-04-04'),(7,4,40,'2026-05-05'),(8,4,40,'2027-01-01'),(9,3,90,'2026-12-31');
""", "expect": [["Cy", 191.0], ["Ana", 110.0]]},
    {"id": "count", "kind": "answer", "prompt":
     "How many integers from 1 to 1000 inclusive are divisible by 3 or by 5, but not by 15? End your answer with "
     "a line of the form 'ANSWER: <number>'.", "expect": "401"},
    {"id": "schedule", "kind": "answer", "prompt":
     "Five tasks A, B, C, D, E each take 1 hour and run one at a time, starting at 9:00. Constraints: B runs "
     "before D. C runs immediately after A. E is not first and not last. D runs before A. D does not run at 10:00. Which "
     "task runs at 11:00? End your answer with a line of the form 'ANSWER: <letter>'.", "expect": "D"},
    {"id": "trace", "kind": "answer", "prompt":
     "What does this Python program print? End your answer with a line of the form 'ANSWER: <output>'.\n\n"
     "```python\ndef f(xs, acc=[]):\n    acc.append(len(xs))\n    return sum(acc)\n\nprint(f([1, 2]), f([3]), "
     "f([]), f([4, 5, 6], []))\n```", "expect": "2 3 3 3"},
]


def ask(label, base, model, sampling, out):
    with open(out, "a") as fh:
        for p in PROMPTS:
            body = {"model": model, "messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": 16384,
                    "stream": False, **sampling}
            req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=3600) as r:
                d = json.loads(r.read())
            wall = time.monotonic() - t0
            m = d["choices"][0]["message"]
            rec = {"label": label, "id": p["id"], "wall_s": round(wall, 1), "usage": d.get("usage"),
                   "finish": d["choices"][0].get("finish_reason"), "content": m.get("content") or "",
                   "reasoning_chars": len(m.get("reasoning_content") or m.get("reasoning") or "")}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(label, p["id"], rec["wall_s"], "s", (d.get("usage") or {}).get("completion_tokens"), "tok", flush=True)


def block(text, lang):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.findall(r"```(?:%s)?\s*\n(.*?)```" % lang, text, flags=re.S | re.I)
    return m[-1] if m else text


def score_one(p, content):
    if p["kind"] == "code":
        code = block(content, "python") + "\n" + p["test"]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.py")
            open(path, "w").write(code)
            try:
                r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=20)
            except subprocess.TimeoutExpired:
                return False, "timeout"
        return "PASS" in r.stdout, (r.stderr.strip().splitlines() or [""])[-1][:160]
    if p["kind"] == "sql":
        import sqlite3
        db = sqlite3.connect(":memory:")
        db.executescript(p["setup"])
        try:
            rows = [list(r) for r in db.execute(block(content, "sql"))]
        except Exception as e:
            return False, repr(e)[:160]
        return rows == p["expect"], str(rows)[:160]
    found = re.findall(r"ANSWER:\s*\**\s*`?([^\n`*]+)", re.sub(r"<think>.*?</think>", "", content, flags=re.S))
    got = found[-1].strip().rstrip(".") if found else ""
    return got == p["expect"], got[:80]


def score(path):
    by_id = {p["id"]: p for p in PROMPTS}
    for line in open(path):
        rec = json.loads(line)
        ok, note = score_one(by_id[rec["id"]], rec["content"])
        u = rec.get("usage") or {}
        print(f'{rec["label"]:10} {rec["id"]:9} {"PASS" if ok else "FAIL"}  {u.get("completion_tokens")!s:>6} tok '
              f'{rec["wall_s"]:>7} s  finish={rec["finish"]}  {note}')


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        ask(sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5]), sys.argv[6])
    else:
        score(sys.argv[2])
