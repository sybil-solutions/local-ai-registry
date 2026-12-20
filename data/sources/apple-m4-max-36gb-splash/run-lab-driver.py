#!/usr/bin/env python3
"""Owner-machine lab run for the two Splash recipes (Qwen4-35B-A3B 1024k, Muse-Glimmer-1.5-30B 256k).
Starts the frozen launch command from registry/launches, runs lab/lab.py try --on endpoint, keeps
server.log + memwatch.jsonl + host-at-start.txt + smoke.log + lab-try.log per recipe. One engine at a time.
The 512k Muse variant was tried with this driver and dropped (see ../README.md); its job is not listed."""
import datetime, json, os, pathlib, re, shutil, signal, subprocess, sys, time, urllib.request

HOME = pathlib.Path.home()
REPO = HOME / "dev/lar"
RUN = HOME / "ai-work/splash-lab-run"
SRC = HOME / "ai-work/splash-lab-runs"
TARBALL = HOME / ".hermes/cache/scratch/splash19/splash-1.9.0-arm64-macos26.tar.gz"
HF = HOME / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c"
ENDPOINT = "http://127.0.0.1:8080"
timeout_s = int(os.environ.get("LAB_TIMEOUT", "9000"))

JOBS = [
    dict(tag="qwen4-35b-a3b", launch="splash-qwen4-35b-a3b-ud-q4-k-m-dflash2-1024k-m4-max-36gb",
         weights="unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c", model="qwen4-35b-a3b"),
    dict(tag="muse-256", launch="splash-muse-glimmer-1.5-30b-ud-q4-k-xl-dflash2-256k-m4-max-36gb",
         weights="unsloth/Muse-Glimmer-1.5-30B-GGUF@ed6648bec6218743a833b54606b4ab8a6fce0d87", model="muse-glimmer-1.5-30b"),
]


def say(msg):
    print(f"[driver {datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    top = RUN / "splash-1.9.0-arm64-macos26"
    if not (top / "engine/splash").exists():
        subprocess.run(["tar", "xzf", str(TARBALL), "-C", str(RUN)], check=True)
    (RUN / "models").mkdir(exist_ok=True)
    links = {}
    q = RUN / "models/unsloth-Qwen4-35B-A3B-GGUF-85a51187"
    links[q / "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"] = HF / "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    links[q / "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"] = HF / "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    links[q / "mmproj-BF16.gguf"] = HF / "mmproj-BF16.gguf"
    d = RUN / "models/incoai-Qwen4-35B-A3B-DFlash2-c5a91526"
    links[d / "config.json"] = HOME / ".hermes/models/drafts/Qwen4-35B-A3B-DFlash2-inco/config.json"
    links[d / "model.safetensors"] = HOME / ".hermes/models/drafts/Qwen4-35B-A3B-DFlash2-inco/model.safetensors"
    m = RUN / "models/unsloth-Muse-Glimmer-1.5-30B-GGUF-ed6648be"
    links[m / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"] = HOME / ".hermes/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
    links[m / "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"] = HOME / ".hermes/models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
    a = RUN / "models/meta-models-Muse-Glimmer-1.5-30B-assistant-f8417c12"
    links[a / "config.json"] = HOME / ".hermes/models/muse-glimmer-1.5/dflash-assistant-bf16/config.json"
    links[a / "model.safetensors"] = HOME / ".hermes/models/muse-glimmer-1.5/dflash-assistant-bf16/model.safetensors"
    for link, target in links.items():
        link.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            raise SystemExit(f"missing source {target}")
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
    shutil.copy(pathlib.Path(__file__).resolve().parent / "memwatch.py", RUN / "memwatch.py")
    say(f"prepared {RUN} ({len(links)} weight links)")


def http(method, path, body=None, timeout=60):
    req = urllib.request.Request(ENDPOINT + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:500]


def wait_health(proc, timeout):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(ENDPOINT + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(5)
    return False


def eject_router():
    try:
        req = urllib.request.Request("http://127.0.0.1:8010/router/eject", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            say(f"router eject -> {r.status} {r.read().decode()[:120]}")
    except Exception as e:
        say(f"router eject failed: {e!r}")
    for _ in range(30):
        out = subprocess.run(["pgrep", "-fl", "serve-native"], capture_output=True, text=True).stdout
        if not out.strip():
            return
        time.sleep(2)
    say("WARNING: an engine is still running after eject")


def engine_pid():
    out = subprocess.run(["pgrep", "-f", "engine/splash serve-native"], capture_output=True, text=True).stdout.split()
    return int(out[-1]) if out else None


def run_job(job):
    logs = SRC / job["tag"]
    logs.mkdir(parents=True, exist_ok=True)
    for f in ("server.log", "memwatch.jsonl", "lab-try.log", "smoke.log", "host-at-start.txt"):
        p = logs / f
        if p.exists():
            p.unlink()
    launch = json.loads((REPO / "registry/launches" / f"{job['launch']}.json").read_text())
    cmd = launch["command"]
    eject_router()
    started = datetime.datetime.now()
    (logs / "host-at-start.txt").write_text(
        f"{started:%a %b %d %H:%M:%S %Z %Y}\n"
        + subprocess.run(["sysctl", f"iogpu.wired_limit_mb"], capture_output=True, text=True).stdout
        + subprocess.run(["sysctl", "iogpu.wired_limit_mb", "hw.memsize"], capture_output=True, text=True).stdout
        + subprocess.run(["sw_vers"], capture_output=True, text=True).stdout
        + f"argv: {' '.join(cmd)}\n", encoding="utf-8")
    say(f"{job['tag']}: starting {cmd[0]}")
    logf = (logs / "server.log").open("w")
    proc = subprocess.Popen(["./" + cmd[0]] + cmd[1:], cwd=str(RUN), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    (logs / "server.pid").write_text(str(proc.pid))
    # wait for the engine child to appear, then sample it
    ep = None
    for _ in range(120):
        if proc.poll() is not None:
            break
        kids = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()
        for c in kids:
            cl = subprocess.run(["ps", "-o", "command=", "-p", c], capture_output=True, text=True).stdout
            if "engine/splash serve-native" in cl:
                ep = int(c)
                break
        if ep:
            break
        time.sleep(2)
    if ep:
        mw = subprocess.Popen([sys.executable, "-I", str(RUN / "memwatch.py"), str(ep), str(logs / "memwatch.jsonl")])
        (logs / "memwatch.pid").write_text(str(mw.pid))
    ready = wait_health(proc, 1200)
    say(f"{job['tag']}: ready={ready} after {(datetime.datetime.now() - started).total_seconds():.0f}s engine_pid={ep}")
    smoke = []
    smoke.append(f"health={ready}")
    if ready:
        s, b = http("GET", "/v1/models")
        smoke.append(f"models {s}: {b[:400]}")
        s, b = http("POST", "/tokenize", {"content": "hello world"})
        smoke.append(f"tokenize {s}: {b[:200]}")
        s, b = http("POST", "/tokenize", {"prompt": "hello world"})
        smoke.append(f"tokenize-prompt {s}: {b[:200]}")
    (logs / "smoke.log").write_text("\n".join(smoke) + "\n", encoding="utf-8")
    say(f"{job['tag']}: smoke " + " | ".join(x[:110] for x in smoke))
    ok_tok = any(x.startswith("tokenize 200") for x in smoke)
    if not ready or not ok_tok:
        say(f"{job['tag']}: SMOKE FAILED, server.log tail: " + (logs / "server.log").read_text()[-1500:])
        stop(proc)
        return False
    lf = (logs / "lab-try.log").open("w")
    try:
        r = subprocess.run([sys.executable, "lab/lab.py", "try", job["weights"], "--model", job["model"], "--engine", job["launch"],
                            "--card", "apple-m4-max-36gb", "--on", "endpoint", "--endpoint", ENDPOINT, "--gpu", "Apple M4 Max"],
                           cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    lf.close()
    say(f"{job['tag']}: lab try rc={rc}: " + (logs / "lab-try.log").read_text()[-400:].replace("\n", " | "))
    say(f"{job['tag']}: server.log tail: " + (logs / "server.log").read_text()[-300:].replace("\n", " | "))
    stop(proc)
    time.sleep(15)
    return rc == 0


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for _ in range(30):
        if proc.poll() is not None:
            break
        time.sleep(1)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(3)
    subprocess.run(["pkill", "-f", "splash-1.9.0-arm64-macos26/.*launcher.py"], capture_output=True)


if __name__ == "__main__":
    prepare()
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    if only:
        JOBS[:] = [j for j in JOBS if j["tag"] in only]
    results = {}
    for job in JOBS:
        try:
            results[job["tag"]] = run_job(job)
        except Exception as e:
            results[job["tag"]] = f"EXC {e!r}"
            say(f"{job['tag']}: exception {e!r}")
    say(f"DONE {json.dumps(results)}")
