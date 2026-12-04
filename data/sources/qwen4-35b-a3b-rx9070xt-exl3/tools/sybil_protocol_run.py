#!/usr/bin/env python3
"""Sybil Solutions recipe measurement runner for TabbyAPI (OpenAI-compatible) on AMD RX 9070 XT.

Runs on an already-running endpoint (or starts one cleanly) and captures:
  1. local-ai-recipe-kit/tools/memwatch.sh (+ AMD sysfs VRAM/power sidecar CSV)
  2. local-ai-registry/lab/lab.py exact 6 gates (load, chat, reasoning, tools, context, speed)
  3. local-ai-recipe-kit/tools/needle.py unmodified at 131072 and 245760 tokens
  4. PROTOCOL.md sweep faithfully adapted to OpenAI streaming endpoints:
     - 512-token warmup (unrecorded)
     - Prefill 8k, 16k, 32k, 64k x 3 reps fresh non-repeating prompts (TTFT-based tok/s)
     - Decode C=1, 2, 3, 4 x 2 rounds distinct short prompts, uncapped to natural EOS,
       cache-bust nonce + SHA-256 evidence, AMD GPU power sampled every 0.25s
     - Decode C1@32k context x 2 rounds
"""
import argparse
import glob
import hashlib
import json
import os
import random
import secrets
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

KIT_DIR = Path(os.environ.get("SYBIL_KIT_DIR", "~/Projects/inkling-bounty/local-ai-recipe-kit")).expanduser()
REG_DIR = Path(os.environ.get("LOCAL_AI_REGISTRY_DIR", "~/Projects/exl3-rdna4/local-ai-registry")).expanduser()

TOPICS = [
    "the history of the printing press",
    "how a jet engine works",
    "the causes of the French revolution",
    "photosynthesis in C4 plants",
    "how TCP congestion control works",
    "the life cycle of stars",
    "how vaccines train the immune system",
    "the economics of container shipping",
    "how compilers optimise loops",
    "the geology of volcanoes",
    "the rules and strategy of chess openings",
    "how GPS determines position",
    "the history of the bicycle",
    "how noise-cancelling headphones work",
    "the water cycle",
    "how databases implement transactions",
]

WORDS = (
    "river mountain lantern harbor orchard meadow copper violet thunder glacier canyon ember willow falcon "
    "compass quartz maple tide prairie beacon cobalt saffron marble lagoon summit basalt heron juniper "
    "archive ledger turbine lattice prism vector kernel socket buffer matrix vertex cipher beacon signal "
    "bridge tunnel canal quarry cedar granite velvet nickel timber slate bronze anchor compass spindle"
).split()


def find_amd_gpu_paths():
    best = None
    best_tot = -1
    for p in glob.glob("/sys/class/drm/card[0-9]*/device/mem_info_vram_total"):
        try:
            tot = int(Path(p).read_text().strip())
        except Exception:
            continue
        if tot > best_tot:
            best_tot = tot
            dev = Path(p).parent
            pw_files = glob.glob(str(dev / "hwmon" / "hwmon*" / "power1_average")) + glob.glob(
                str(dev / "hwmon" / "hwmon*" / "power1_input")
            )
            best = (dev / "mem_info_vram_used", Path(pw_files[0]) if pw_files else None, tot // (1024 * 1024))
    return best


class AmdPower:
    def __init__(self, pw_path: Path | None):
        self.pw_path = pw_path
        self.samples: list[float] = []
        self.on = False

    def __enter__(self):
        self.on = True

        def run():
            while self.on:
                if self.pw_path is not None:
                    try:
                        uw = int(self.pw_path.read_text().strip())
                        self.samples.append(uw / 1e6)
                    except Exception:
                        pass
                time.sleep(0.25)

        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.on = False
        self.t.join(timeout=4)

    def mean(self):
        return round(sum(self.samples) / len(self.samples), 1) if self.samples else None


def med(xs):
    return {"median": round(statistics.median(xs), 2), "min": round(min(xs), 2), "max": round(max(xs), 2), "n": len(xs), "all": xs}


def post_chat_stream(url: str, payload: dict, first_only: bool = False, timeout: int = 7200):
    body = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    times: list[float] = []
    usage = None
    finish = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            b = line[5:].strip()
            if b == "[DONE]":
                break
            ev = json.loads(b)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                delta = ch.get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "") + (delta.get("reasoning") or "")
                if txt:
                    times.append(time.perf_counter())
                    chunks += 1
                    if first_only:
                        break
    return t0, times, usage, finish, chunks


def make_unique_prompt(target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    # Empirically ~1.25 tokens per word + spaces; generate slightly rich unique text and use server-reported prompt_tokens
    n_words = max(64, int(target_tokens * 0.85))
    parts = [f"SESSION_{seed:08x}:"]
    for i in range(0, n_words, 16):
        sent = " ".join(rng.choice(WORDS) for _ in range(16))
        parts.append(f"[{i//16}:{rng.randrange(10000,99999)}] {sent}.")
    return " ".join(parts) + "\nReply with OK."


def run_sweep(url: str, model: str, card: str, config_label: str, out_path: Path, pw_path: Path | None, prefill_lens: list[int], conc_list: list[int], reps: int, dec_reps: int, ctx_len: int):
    nonce = secrets.token_hex(16)
    prompt_hashes: list[str] = []
    res = {
        "card": card,
        "config": config_label,
        "model": model,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "ctx_len": ctx_len,
        "protocol": "sybil-PROTOCOL.md-oai v1",
        "prefill": {},
        "decode": {},
        "status": "RUNNING",
    }

    def save():
        out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")

    seed = int(time.time())
    # 1. Warmup (512-tok unrecorded)
    print("[sweep] warmup 512...", flush=True)
    post_chat_stream(
        url,
        {
            "model": model,
            "messages": [{"role": "user", "content": make_unique_prompt(512, seed)}],
            "temperature": 0,
            "max_tokens": 8,
            "reasoning_effort": "off",
        },
        first_only=False,
    )

    # 2. Prefill 8k -> 16k -> 32k -> 64k (3 reps each, TTFT-based tok/s, exact prompt_tokens from usage)
    for n in prefill_lens:
        if n + 64 > ctx_len:
            res["prefill"][str(n)] = {"skipped": f"> context {ctx_len}"}
            continue
        rates = []
        actual_toks = []
        for rep in range(reps):
            prompt = make_unique_prompt(n, seed + 1000 * n + rep)
            t0, times, usage, _, _ = post_chat_stream(
                url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 2,
                    "reasoning_effort": "off",
                },
                first_only=False,
            )
            ptok = (usage or {}).get("prompt_tokens") or n
            ttft = (times[0] - t0) if times else 1e-6
            rate = round(ptok / ttft, 1)
            rates.append(rate)
            actual_toks.append(ptok)
            print(f"[sweep] prefill target={n} actual={ptok} ttft={ttft:.2f}s -> {rate} tok/s", flush=True)
        res["prefill"][str(n)] = {**med(rates), "prompt_tokens": actual_toks}
        save()

    # 3. Decode C=1, 2, 3, 4 (2 rounds each, uncapped natural EOS, thinking off)
    def run_conc(c: int, rnd: int, prefix_text: str | None = None):
        out = [None] * c

        def one(i: int):
            idx = rnd * 100 + i
            user_msg = (
                f"[cache-bust nonce: {nonce}-{idx}]\n"
                f"Write a detailed, well-structured explanation of {TOPICS[idx % len(TOPICS)]} (variant {idx})."
            )
            if prefix_text:
                user_msg = prefix_text + "\n\nNow ignore the log above and answer:\n" + user_msg
            prompt_hashes.append(hashlib.sha256(user_msg.encode()).hexdigest())
            t0, times, usage, finish, chunks = post_chat_stream(
                url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": user_msg}],
                    "temperature": 0,
                    "reasoning_effort": "off",
                    "max_tokens": max(256, min(4096, (ctx_len - (34000 if prefix_text else 1024)) // max(c, 1) - 64)),
                },
                first_only=False,
            )
            ntok = (usage or {}).get("completion_tokens") or chunks
            out[i] = {
                "t0": t0,
                "first": times[0] if times else t0,
                "last": times[-1] if times else t0,
                "tokens": ntok,
                "prompt_tokens": (usage or {}).get("prompt_tokens"),
                "finish": finish,
            }

        ths = [threading.Thread(target=one, args=(i,)) for i in range(c)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        tot = sum(o["tokens"] for o in out)
        span = max(o["last"] for o in out) - min(o["first"] for o in out)
        per = [(o["tokens"] - 1) / (o["last"] - o["first"]) for o in out if o["tokens"] > 1 and o["last"] > o["first"]]
        return {
            "aggregate": round(tot / max(span, 1e-6), 2),
            "per_stream_mean": round(statistics.mean(per), 2) if per else 0.0,
            "per_stream_min": round(min(per), 2) if per else 0.0,
            "tokens": tot,
            "finish": sorted({o["finish"] for o in out if o["finish"]}),
            "ttft_max": round(max(o["first"] - o["t0"] for o in out), 2),
        }

    for c in conc_list:
        with AmdPower(pw_path) as pw:
            rounds = [run_conc(c, r) for r in range(dec_reps)]
        agg = [r["aggregate"] for r in rounds]
        res["decode"][f"C{c}"] = {
            "aggregate": med(agg),
            "per_stream_mean": med([r["per_stream_mean"] for r in rounds]),
            "rounds": rounds,
            "gpu_power_w_mean": pw.mean(),
        }
        print(
            f"[sweep] decode C{c}: aggregate {statistics.median(agg):.2f} tok/s, "
            f"per-stream {statistics.median([r['per_stream_mean'] for r in rounds]):.2f}, power {pw.mean()} W",
            flush=True,
        )
        save()

    # C1 @ 32k context
    if ctx_len > 40000:
        pre = make_unique_prompt(32768, seed + 99)
        with AmdPower(pw_path) as pw:
            rounds = [run_conc(1, 90 + i, prefix_text=pre) for i in range(dec_reps)]
        agg = [r["aggregate"] for r in rounds]
        res["decode"]["C1@32k"] = {
            "aggregate": med(agg),
            "rounds": rounds,
            "gpu_power_w_mean": pw.mean(),
        }
        print(f"[sweep] decode C1@32k: {statistics.median(agg):.2f} tok/s, power {pw.mean()} W", flush=True)
        save()

    res["prompt_sha256"] = prompt_hashes
    res["nonce_prefix"] = nonce
    res["status"] = "DONE"
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save()
    return res


def run_registry_gates(url: str, ctx: int, out_path: Path):
    sys.path.insert(0, str(REG_DIR / "lab"))
    import lab  # type: ignore

    print(f"[gates] running local-ai-registry 6 gates at ctx={ctx}...", flush=True)
    passed, proof, ev = lab.gates(url, {"ctx": ctx})
    result = {"passed": passed, "proof": proof, "evidence": ev, "ctx": ctx}
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[gates] passed={passed} proof={json.dumps(proof)}", flush=True)
    return result


def run_kit_needle(url: str, tokens: int, depth: float, out_path: Path):
    print(f"[needle] running local-ai-recipe-kit/tools/needle.py tokens={tokens} depth={depth}...", flush=True)
    cmd = [sys.executable, str(KIT_DIR / "tools" / "needle.py"), "--url", url, "--tokens", str(tokens), "--depth", str(depth), "--out", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    print(f"[needle] rc={proc.returncode} stdout={proc.stdout.strip()}", flush=True)
    if proc.stderr.strip():
        print(f"[needle] stderr={proc.stderr.strip()}", flush=True)
    return proc.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18082")
    ap.add_argument("--model", default="Qwen4-35B-A3B-EXL3-3.65bpw")
    ap.add_argument("--card", default="rx9070xt")
    ap.add_argument("--config-label", default="exllamav3-ba401909-rdna4-split96-256k-q4-mtp")
    ap.add_argument("--out-dir", default=str(Path("~/Projects/exl3-rdna4/qwen4/results/sybil").expanduser()))
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--gate-ctx", type=int, default=262144)
    ap.add_argument("--skip-gates", action="store_true")
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--skip-needles", action="store_true")
    ap.add_argument("--needle-tokens", type=int, nargs="*", default=[131072, 245760])
    ap.add_argument("--prefill", type=int, nargs="*", default=[8192, 16384, 32768, 65536])
    ap.add_argument("--conc", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--dec-reps", type=int, default=2)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = find_amd_gpu_paths()
    vram_path = gpu_info[0] if gpu_info else None
    pw_path = gpu_info[1] if gpu_info else None

    # Start memwatch.sh + AMD VRAM sidecar logger
    mw_csv = out_dir / "memwatch.csv"
    amd_csv = out_dir / "amd_vram_power.csv"
    mw_proc = subprocess.Popen(
        ["bash", str(KIT_DIR / "tools" / "memwatch.sh"), str(mw_csv)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    stop_amd = threading.Event()

    def amd_watch():
        with open(amd_csv, "w") as f:
            f.write("t,vram_used_mib,power_w\n")
            while not stop_amd.is_set():
                v = ""
                p = ""
                if vram_path:
                    try:
                        v = f"{int(vram_path.read_text().strip()) / (1024*1024):.1f}"
                    except Exception:
                        pass
                if pw_path:
                    try:
                        p = f"{int(pw_path.read_text().strip()) / 1e6:.1f}"
                    except Exception:
                        pass
                f.write(f"{int(time.time())},{v},{p}\n")
                f.flush()
                stop_amd.wait(1.0)

    amd_th = threading.Thread(target=amd_watch, daemon=True)
    amd_th.start()

    try:
        summary = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "url": a.url, "model": a.model}
        if not a.skip_sweep:
            summary["sweep"] = run_sweep(
                a.url, a.model, a.card, a.config_label, out_dir / "sweep.json", pw_path,
                a.prefill, a.conc, a.reps, a.dec_reps, a.ctx,
            )
        if not a.skip_needles:
            summary["needles"] = {}
            for nt in a.needle_tokens:
                np = out_dir / f"needle_{nt}.json"
                ok = run_kit_needle(a.url, nt, 0.6, np)
                summary["needles"][str(nt)] = json.loads(np.read_text()) if np.exists() else {"pass": False, "ok": ok}
        if not a.skip_gates:
            summary["registry_gates"] = run_registry_gates(a.url, a.gate_ctx, out_dir / "registry_gates.json")
        summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        (out_dir / "sybil_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[sybil] ALL DONE -> {out_dir / 'sybil_summary.json'}", flush=True)
    finally:
        stop_amd.set()
        amd_th.join(timeout=3)
        try:
            os.killpg(mw_proc.pid, signal.SIGTERM)
            mw_proc.wait(timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    main()
