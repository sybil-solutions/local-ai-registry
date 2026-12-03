#!/usr/bin/env python3
"""Send test-card.png to the OpenAI-compatible endpoint, print the answer and pass/fail (needs 4729, a red circle and a blue square,
paired that way round: "blue circle and red square" fails)."""
import base64, json, os, re, sys, time, urllib.request
url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18080") + "/v1/chat/completions"
img = base64.b64encode(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("IMG", "test-card.png")), "rb").read()).decode()
body = {"model": "inkling-2-mini", "max_tokens": 2048, "temperature": 0.6, "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
    {"type": "text", "text": "What number is written in this image, and what two coloured shapes are there? Answer in one line."}]}]}
t = time.monotonic()
r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
ans = r["choices"][0]["message"].get("content") or ""
low = ans.lower()
# each colour must name its own shape, within a couple of words ("red circle", "red filled circle")
red_circle = re.search(r"\bred\W+(?:\w+\W+){0,2}circle", low)
blue_square = re.search(r"\bblue\W+(?:\w+\W+){0,2}(?:square|rectangle)", low)
swapped = re.search(r"\bblue\W+(?:\w+\W+){0,2}circle|\bred\W+(?:\w+\W+){0,2}(?:square|rectangle)", low)
ok = "4729" in ans and bool(red_circle) and bool(blue_square) and not swapped
print(json.dumps({"answer": ans, "prompt_tokens": r["usage"]["prompt_tokens"], "seconds": round(time.monotonic() - t, 1), "pass": ok}))
sys.exit(0 if ok else 1)
