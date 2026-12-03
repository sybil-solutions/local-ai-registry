#!/usr/bin/env python3
"""Send test-card.png to the OpenAI-compatible endpoint, print the answer and pass/fail. Passes when the answer has the
number 4729 (as a whole number) and pairs red with the circle and blue with the square (or rectangle), each colour with
the first shape after it, and nothing else ("blue circle and red square" fails, so does "red and blue circle")."""
import base64, json, os, re, sys, time, urllib.request

COLOURS = {"red", "blue"}
SHAPES = {"circle": "circle", "square": "square", "rectangle": "square"}


def pairs(text):
    """(colour, shape) for each colour word and the first shape word after it, unless another colour comes first."""
    words = re.findall(r"[a-z]+", text.lower())
    out = set()
    for i, w in enumerate(words):
        if w not in COLOURS:
            continue
        for v in words[i + 1:]:
            if v in COLOURS:
                break
            if v in SHAPES:
                out.add((w, SHAPES[v]))
                break
    return out


def ok(ans):
    return bool(re.search(r"(?<!\d)4729(?!\d)", ans)) and pairs(ans) == {("red", "circle"), ("blue", "square")}


if __name__ == "__main__":
    url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18080") + "/v1/chat/completions"
    img = base64.b64encode(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("IMG", "test-card.png")), "rb").read()).decode()
    body = {"model": "inkling-2-mini", "max_tokens": 2048, "temperature": 0.6, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
        {"type": "text", "text": "What number is written in this image, and what two coloured shapes are there? Answer in one line."}]}]}
    t = time.monotonic()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    ans = r["choices"][0]["message"].get("content") or ""
    passed = ok(ans)
    print(json.dumps({"answer": ans, "prompt_tokens": r["usage"]["prompt_tokens"], "seconds": round(time.monotonic() - t, 1), "pass": passed}))
    sys.exit(0 if passed else 1)
