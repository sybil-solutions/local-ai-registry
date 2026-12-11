#!/usr/bin/env python3
"""Tool-call check for an OpenAI-compatible server (standard library only).

  python3 -I toolcheck.py <base_url> <model> <out.jsonl> [<extra-body-json>]

1. gate: the registry lab's tools gate. Call get_weather(Paris), then repeat a random code from the tool result.
2. pick: three tools; the prompt needs convert_currency with the right arguments.
3. none: tools offered, but the question needs none; the model must answer without a call.
"""
import json, secrets, sys, time, urllib.request

base, model, out = sys.argv[1:4]
extra = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}


def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


WEATHER = fn("get_weather", "Current weather for a city", {"city": {"type": "string"}}, ["city"])
FX = fn("convert_currency", "Convert an amount between ISO 4217 currencies",
        {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, ["amount", "from", "to"])
SEARCH = fn("search_files", "Search local files by name", {"query": {"type": "string"}}, ["query"])


def chat(msgs, tools):
    body = {"model": model, "messages": msgs, "tools": tools, "max_tokens": 8192, "stream": False, **extra}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    return d["choices"][0], round(time.monotonic() - t0, 1)


def args_of(call):
    try:
        return json.loads(call["function"]["arguments"])
    except (ValueError, KeyError, TypeError):
        return {}


results = []
# 1. gate
msgs = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool and repeat the code it gives you."}]
c, w1 = chat(msgs, [WEATHER])
calls = c["message"].get("tool_calls") or []
first = bool(calls) and calls[0]["function"]["name"] == "get_weather" and "paris" in str(args_of(calls[0]).get("city", "")).lower()
reply, code, w2 = "", "", 0
if first:
    code = secrets.token_hex(4)
    msgs += [{"role": "assistant", "content": c["message"].get("content") or "", "tool_calls": calls},
             {"role": "tool", "tool_call_id": calls[0].get("id", "0"),
              "content": json.dumps({"city": "Paris", "temp_c": 17, "sky": "overcast", "code": code})}]
    c2, w2 = chat(msgs, [WEATHER])
    reply = c2["message"].get("content") or ""
results.append({"id": "gate", "pass": first and code in reply, "call": calls[:1], "reply": reply[-200:], "wall_s": w1 + w2})
# 2. pick
c, w = chat([{"role": "user", "content": "How much is 250 euros in Japanese yen today? Use a tool."}], [WEATHER, FX, SEARCH])
calls = c["message"].get("tool_calls") or []
a = args_of(calls[0]) if calls else {}
ok = (bool(calls) and calls[0]["function"]["name"] == "convert_currency" and float(a.get("amount", 0)) == 250
      and str(a.get("from", "")).upper() == "EUR" and str(a.get("to", "")).upper() == "JPY")
results.append({"id": "pick", "pass": ok, "call": calls[:1], "wall_s": w})
# 3. none
c, w = chat([{"role": "user", "content": "What is the capital of Japan? Answer in one word."}], [WEATHER, FX, SEARCH])
calls = c["message"].get("tool_calls") or []
content = c["message"].get("content") or ""
results.append({"id": "none", "pass": not calls and "tokyo" in content.lower(), "call": calls[:1],
                "reply": content[-200:], "wall_s": w})
with open(out, "a") as fh:
    for r in results:
        fh.write(json.dumps(r) + "\n")
        print(r["id"], "PASS" if r["pass"] else "FAIL", r["wall_s"], "s", json.dumps(r["call"])[:200])
