#!/usr/bin/env python3
"""OpenAI-streaming adaptation of local-ai-recipe-kit tools/sweep.py (kit ef9782c) for TabbyAPI, which has no SGLang
/generate, /tokenize or /server_info. Same protocol (PROTOCOL.md); only the transport changes:
  - prompts go to /v1/completions as text: random ids are decoded with /v1/token/decode and the prompt length is the
    server's own count (/v1/token/encode of that text); context length comes from /v1/model
  - prefill probes stop reading after the first streamed token, as the kit does (max_tokens 16 so the server does not
    keep generating after the client leaves); decode requests are uncapped (max_tokens = remaining context)
  - completion tokens come from the server's usage (stream_options.include_usage), not from counting chunks
Campaign sweep protocol (mandatory for every speed claim, both cards). See PROTOCOL.md.

  1. warm-up (512-token request, not recorded)
  2. PREFILL 8k -> 16k -> 32k -> 64k: REPS fresh random-token prompts each (unique ids, no radix hits), TTFT-based
     tok/s; median + min/max. After each length the median is compared with bench/best_known.json[card]; if it is
     below (1 - TOL) x best known the sweep EXITS EARLY (exit code 3, status EARLY_EXIT in the JSON).
  3. DECODE concurrency C = 1,2,3,4 (+ --high list, e.g. 8 16 32): C simultaneous chat requests with distinct short
     prompts, completions run to natural EOS (max_new_tokens = remaining context: uncapped), REPS rounds per C.
     aggregate tok/s = all completion tokens / (last token time - first first-token time); per-stream tok/s =
     (n-1)/(t_last - t_first) per request. Also C1 decode at 32k context. Early-exit check vs best known C1/C4.
  --update-best rewrites best_known.json entries this run beat (only for a full, non-early-exit run).
"""
import argparse, json, os, random, statistics, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TOPICS = ["the history of the printing press", "how a jet engine works", "the causes of the French revolution",
          "photosynthesis in C4 plants", "how TCP congestion control works", "the life cycle of stars",
          "how vaccines train the immune system", "the economics of container shipping", "how compilers optimise loops",
          "the geology of volcanoes", "the rules and strategy of chess openings", "how GPS determines position",
          "the history of the bicycle", "how noise-cancelling headphones work", "the water cycle",
          "how databases implement transactions"]


def post(url, payload, first_only=False, timeout=7200):
    payload = dict(payload); payload.setdefault("model", "x"); payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); times = []; last = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            j = json.loads(body)
            if j.get("choices") and (j["choices"][0].get("text") or j["choices"][0].get("finish_reason")):
                times.append(time.perf_counter()); last = dict(last or {}, finish=j["choices"][0].get("finish_reason") or (last or {}).get("finish"))
            if j.get("usage"):
                last = dict(last or {}, usage=j["usage"])
            if first_only:
                break
    return t0, times, last


def _j(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def tokenize(url, text):
    return _j(url, "/v1/token/encode", {"text": text, "add_bos_token": False, "encode_special_tokens": True})["tokens"]


def detok(url, ids):
    return _j(url, "/v1/token/decode", {"tokens": ids, "decode_special_tokens": False})["text"]


def rand_ids(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 150000) for _ in range(n)]


NONCE = __import__("secrets").token_hex(16)
PROMPT_HASHES = []


def chat_ids(url, i):
    t = (f"<|im_start|>user\n[cache-bust nonce: {NONCE}-{i}]\nWrite a detailed, well-structured explanation of {TOPICS[i % len(TOPICS)]} "
         f"(variant {i}).<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    PROMPT_HASHES.append(__import__("hashlib").sha256(t.encode()).hexdigest())
    return t


class Power:
    """nvidia-smi power.draw sampled every 0.25 s while active (NVIDIA only; silently absent elsewhere)."""
    def __init__(self):
        self.samples, self.on = [], False
    def __enter__(self):
        import subprocess
        self.on = True
        def run():
            while self.on:
                try:
                    o = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=5).stdout.split()
                    if o: self.samples.append(sum(float(x) for x in o))
                except Exception:
                    # AMD (adaptation): amdgpu hwmon power1_average in microwatts, summed over GPUs > 20 GB VRAM
                    import glob
                    w = 0.0
                    for d in glob.glob("/sys/class/drm/card[0-9]*/device"):
                        try:
                            if int(open(d + "/mem_info_vram_total").read()) > 2e10:
                                w += sum(int(open(f).read()) / 1e6 for f in glob.glob(d + "/hwmon/hwmon*/power1_average"))
                        except Exception:
                            pass
                    if w: self.samples.append(w)
                time.sleep(0.25)
        self.t = threading.Thread(target=run, daemon=True); self.t.start(); return self
    def __exit__(self, *a):
        self.on = False; self.t.join(timeout=6)
    def mean(self):
        return round(sum(self.samples) / len(self.samples), 1) if self.samples else None


def med(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs), "all": xs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30100")
    ap.add_argument("--card", required=True, help="key in best_known.json, e.g. rtx3090 / b70")
    ap.add_argument("--config", required=True, help="label: commit + env summary")
    ap.add_argument("--prefill", type=int, nargs="*", default=[8192, 16384, 32768, 65536])
    ap.add_argument("--conc", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--high", type=int, nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--dec-reps", type=int, default=2)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--no-early-exit", action="store_true")
    ap.add_argument("--update-best", action="store_true")
    ap.add_argument("--best", help="best-known JSON for early exit (default reference/best_known.json)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bk_path = a.best or os.path.join(HERE, "..", "reference", "best_known.json")
    best_all = json.load(open(bk_path)) if os.path.exists(bk_path) else {}
    best = best_all.get(a.card, {})
    info = json.loads(urllib.request.urlopen(a.url + "/v1/model", timeout=30).read())
    mp = info.get("parameters") or {}
    ctx_len = int(mp.get("max_seq_len") or 131072)
    info = {"server_args": {"context_length": ctx_len, "max_running_requests": mp.get("max_batch_size"),
                            "chunked_prefill_size": mp.get("chunk_size"), "kv_cache_dtype": mp.get("cache_mode")}}
    res = {"card": a.card, "config": a.config, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ctx_len": ctx_len,
           "protocol": "bench/sweep.py v1 (OpenAI-streaming adaptation for TabbyAPI)", "tol": a.tol, "best_known_before": best,
           "server_args": {k: (info.get("server_args") or info).get(k) for k in
                           ("max_running_requests", "chunked_prefill_size", "kv_cache_dtype", "context_length")},
           "prefill": {}, "decode": {}, "status": "RUNNING"}

    def save():
        json.dump(res, open(a.out, "w"), indent=1)

    def gate(key, val):
        b = best.get(key)
        ok = b is None or val >= (1 - a.tol) * b
        res.setdefault("gates", {})[key] = {"value": round(val, 2), "best_known": b, "pass": ok}
        if not ok and not a.no_early_exit:
            res["status"] = f"EARLY_EXIT at {key}: {val:.1f} < {(1 - a.tol):.2f} x best {b}"
            save(); print(res["status"], flush=True); sys.exit(3)

    seed = int(time.time())
    post(a.url, {"prompt": detok(a.url, rand_ids(512, seed)), "temperature": 0, "max_tokens": 16, "stream": True}, True)
    for n in a.prefill:
        if n + 64 > ctx_len:
            res["prefill"][str(n)] = {"skipped": f"> context {ctx_len}"}; continue
        rates = []
        for rep in range(a.reps):
            txt = detok(a.url, rand_ids(n, seed + 1000 * n + rep)); m = len(tokenize(a.url, txt))
            t0, times, _ = post(a.url, {"prompt": txt, "temperature": 0, "max_tokens": 16, "stream": True}, True)
            rates.append(round(m / (times[0] - t0), 1))
            print(f"prefill {n}: {rates[-1]} tok/s", flush=True)
        res["prefill"][str(n)] = med(rates); save()
        gate(f"prefill_{n}", statistics.median(rates))

    def run_conc(c, rnd, prefix=None):
        out = [None] * c
        def one(i):
            txt = (prefix or "") + chat_ids(a.url, rnd * 100 + i); nin = len(tokenize(a.url, txt))
            p = {"prompt": txt, "stream": True, "temperature": 0, "max_tokens": max(64, (ctx_len - nin) // max(c, 1) - 64)}
            t0, times, last = post(a.url, p)
            n = ((last or {}).get("usage") or {}).get("completion_tokens", len(times))
            out[i] = {"t0": t0, "first": times[0], "last": times[-1], "tokens": n, "finish": (last or {}).get("finish")}
        ths = [threading.Thread(target=one, args=(i,)) for i in range(c)]
        [t.start() for t in ths]; [t.join() for t in ths]
        tot = sum(o["tokens"] for o in out)
        span = max(o["last"] for o in out) - min(o["first"] for o in out)
        per = [(o["tokens"] - 1) / (o["last"] - o["first"]) for o in out if o["tokens"] > 1 and o["last"] > o["first"]]
        return {"aggregate": round(tot / span, 2), "per_stream_mean": round(statistics.mean(per), 2),
                "per_stream_min": round(min(per), 2), "tokens": tot,
                "finish": sorted({o["finish"] for o in out if o["finish"]}), "ttft_max": round(max(o["first"] - o["t0"] for o in out), 2)}

    for c in list(a.conc) + list(a.high):
        with Power() as pw:
            rounds = [run_conc(c, r) for r in range(a.dec_reps)]
        agg = [r["aggregate"] for r in rounds]
        res["decode"][f"C{c}"] = {"aggregate": med(agg), "per_stream_mean": med([r["per_stream_mean"] for r in rounds]),
                                   "rounds": rounds, "gpu_power_w_mean": pw.mean()}
        print(f"decode C{c}: aggregate {statistics.median(agg):.2f} tok/s, per-stream "
              f"{statistics.median([r['per_stream_mean'] for r in rounds]):.2f}", flush=True)
        save()
        if c in (1, 4):
            gate(f"decode_C{c}", statistics.median(agg))
    pre = detok(a.url, rand_ids(32768, seed + 99)) if ctx_len > 40000 else None
    if pre:
        r = [run_conc(1, 90 + i, prefix=pre) for i in range(a.dec_reps)]
        res["decode"]["C1@32k"] = {"aggregate": med([x["aggregate"] for x in r]), "rounds": r}
        print(f"decode C1@32k: {statistics.median([x['aggregate'] for x in r]):.2f} tok/s", flush=True)
    res["prompt_sha256"] = PROMPT_HASHES; res["nonce_prefix"] = NONCE
    res["status"] = "DONE"; res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); save()
    if a.update_best:
        for k, g in res.get("gates", {}).items():
            if g["best_known"] is None or g["value"] > g["best_known"]:
                best_all.setdefault(a.card, {})[k] = g["value"]
        json.dump(best_all, open(bk_path, "w"), indent=1)
    print("SWEEP DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
