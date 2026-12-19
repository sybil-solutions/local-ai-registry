#!/usr/bin/env python3
"""Measure a running, accepted launch at C1/C2/C4/C8. No rentals or changes to its acceptance proof."""
import argparse
import concurrent.futures
import datetime as dt
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import statistics
import threading
import time
import urllib.error
import urllib.request

import lab

SUITE = "local-ai-registry/stream-sweep/1"
LEVELS = (1, 2, 4, 8)
PROMPT = "Write a short story of about 200 words about a lighthouse keeper. Include a beginning, middle and end."
RATE_KEYS = ("decode_tps", "wall_tps", "ttft_ms")
DEFAULT_TIMEOUT = 900
MAX_TIMEOUT = 86400


def tag_for(label, index):
    return hashlib.sha256(f"{SUITE}/{label}/{index}".encode()).hexdigest()[:12]


def accepted(recipe, launch):
    proof = recipe["proof"][0]
    tps = proof.get("tps")
    if (proof.get("launch_sha256") != lab.launch_hash(launch)
            or any(proof.get(k) for k in ("legacy", "reported", "proxy", "failed", "withdrawn"))
            or not set(lab.GATES) <= set(proof.get("gates", "").split())
            or type(tps) not in (int, float) or not math.isfinite(tps) or tps < lab.MIN_TPS
            or not proof.get("served") or not proof.get("log")):
        raise ValueError("first run the lab gates on this exact launch")
    return proof


def stream(endpoint, model, tag, epoch, timeout=DEFAULT_TIMEOUT):
    """Retain relative monotonic offsets and server token counts. Do not retain generated text or credentials."""
    body = {"model": model, "messages": [{"role": "user", "content": f"[{tag}] {PROMPT}"}],
            "stream": True, "stream_options": {"include_usage": True}, "temperature": 0}
    headers = {"Content-Type": "application/json", "User-Agent": "local-ai-sweep/1"}
    if os.environ.get("LAB_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LAB_API_KEY"]
    body = lab.strip_diffusion_sampling(body, model)
    req = urllib.request.Request(endpoint + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    first = last = tokens = prompt_tokens = finish = None
    def clock():
        return time.monotonic_ns() - epoch

    start = clock()
    done = False
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for line in response:
            if clock() - start > timeout * 10**9:
                raise TimeoutError(f"stream exceeded {timeout} seconds")
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            now = clock()
            data = json.loads(line[5:])
            if data.get("error"):
                raise ValueError("stream returned an error")
            usage = data.get("usage")
            if usage:
                tokens = usage.get("completion_tokens")
                prompt_tokens = usage.get("prompt_tokens")
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    if first is None:
                        first = now
                    last = now
    if (not done or first is None or last <= first or type(tokens) is not int or tokens < 2
            or type(prompt_tokens) is not int or prompt_tokens < 1 or finish != "stop"):
        raise ValueError(f"unmeasurable response (finish={finish}, reported tokens={tokens})")
    return dict(tag=tag, start_ns=start, first_ns=first, last_ns=last, end_ns=clock(),
                completion_tokens=tokens, prompt_tokens=prompt_tokens, finish=finish)


def metrics(samples):
    """Decode counts exclude one first token per request. Wall time includes queueing and response trailers."""
    tokens = sum(r["completion_tokens"] for r in samples)
    span = max(r["last_ns"] for r in samples) - min(r["first_ns"] for r in samples)
    wall = max(r["end_ns"] for r in samples) - min(r["start_ns"] for r in samples)
    ttft = [r["first_ns"] - r["start_ns"] for r in samples]
    return {"decode_tps": round((tokens - len(samples)) * 1e9 / span, 3),
            "wall_tps": round(tokens * 1e9 / wall, 3), "ttft_ms": round(statistics.median(ttft) / 1e6, 3)}


def medians(waves):
    return {key: statistics.median(w[key] for w in waves) for key in RATE_KEYS}


def burst(endpoint, model, size, label, timeout):
    barrier = threading.Barrier(size, timeout=15)
    epoch = time.monotonic_ns()

    def one(index):
        tag = tag_for(label, index)
        try:
            barrier.wait()
            return stream(endpoint, model, tag, epoch, timeout)
        except urllib.error.HTTPError as error:
            error.close()
            return {"tag": tag, "error": f"HTTP {error.code}"}
        except (ValueError, OSError, TypeError, AttributeError, http.client.HTTPException, threading.BrokenBarrierError) as error:
            return {"tag": tag, "error": type(error).__name__}

    with concurrent.futures.ThreadPoolExecutor(max_workers=size) as pool:
        samples = list(pool.map(one, range(size)))
    if any("error" in r for r in samples):
        return {"requests": samples, "failed": True}
    return {"requests": samples, **metrics(samples)}


def run(endpoint, model, seqs, repeats, limit, timeout=DEFAULT_TIMEOUT):
    warmup = burst(endpoint, model, 1, "warmup", timeout)
    rows = []
    failed = bool(warmup.get("failed"))
    for c in LEVELS:
        row = {"concurrency": c}
        rows.append(row)
        if c > seqs or c > limit or failed:
            row["skipped"] = "capacity" if c > seqs else "requested limit" if c > limit else "prior failure"
            continue
        waves = row["waves"] = []
        for i in range(repeats):
            wave = burst(endpoint, model, c, f"{c}/{i}", timeout)
            waves.append(wave)
            if wave.get("failed"):
                row["failed"] = failed = True
                break
        if not failed:
            row["median"] = medians(waves)
        print(f"C{c} {row.get('median', 'failed')}", flush=True)
    return dict(warmup=warmup, rows=rows, complete=not failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                        help="seconds allowed per response, including reasoning (default: %(default)s)")
    parser.add_argument("--max-concurrency", type=int, choices=LEVELS, default=8)
    args = parser.parse_args()
    if not 1 <= args.waves <= 10:
        parser.error("--waves must be between 1 and 10")
    if not 1 <= args.timeout <= MAX_TIMEOUT:
        parser.error(f"--timeout must be between 1 and {MAX_TIMEOUT} seconds")
    recipe = json.loads(args.recipe.read_bytes())
    launch = lab.render(recipe)
    key = lab.launch_hash(launch)
    try:
        proof = accepted(recipe, launch)
    except ValueError as exc:
        parser.error(str(exc))
    url = args.endpoint.rstrip("/")
    listing, _ = lab.call(url, "/v1/models", timeout=10)
    served = proof["served"]
    entry = next((m for m in listing["data"] if m.get("id") == served), None)
    if not entry:
        parser.error("the endpoint does not serve the accepted model")
    if entry.get("max_model_len") is not None and entry["max_model_len"] != launch["ctx"]:
        parser.error("the endpoint context window differs from this launch")
    at = dt.datetime.now(dt.timezone.utc)
    seqs = launch.get("seqs") or 1
    trace = dict(schema=SUITE, at=at.isoformat(), card=recipe["card"], cards=launch.get("cards", 1),
                 machines=launch.get("machines", 1), model=recipe["model"], served=served, launch_sha256=key,
                 proof_log=proof["log"], seqs=seqs, waves=args.waves, limit=args.max_concurrency,
                 prompt=PROMPT, counts="usage.completion_tokens", timeout_s=args.timeout,
                 **run(url, served, seqs, args.waves, args.max_concurrency, args.timeout))
    output = lab.save_attempt(f"{recipe['card']}.{args.recipe.stem}.{at:%Y%m%dT%H%M%S}", ".sweep.json",
                              json.dumps(trace, indent=2, allow_nan=False) + "\n")
    print(f"Evidence {output.relative_to(lab.ROOT)}")
    return 0 if trace["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
