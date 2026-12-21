"""Local AI registry, Python. Standard library only.

    from local_ai_registry import pick, command
    print(command(pick("NVIDIA GeForce RTX 4090", vram=24)))

    python3 local_ai_registry.py "RTX 4090" 24      # prints the command for your GPU
"""
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request

URL = "https://local.sybilsolutions.ai/api/v2/catalog.json"
RELEASE_URL = "https://raw.githubusercontent.com/sybil-solutions/local-ai-registry/main/dist/release.json"
_cache = {}
MAX_CATALOG = 64_000_000


def _get(url, limit):
    req = urllib.request.Request(url, headers={"User-Agent": "local-ai-registry-sdk/1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read(limit + 1)
        if len(data) > limit:
            raise ValueError("registry response exceeds size limit")
        return data


def _load(url):
    manifest = urllib.parse.urlsplit(url).path.endswith("/release.json")
    source = json.loads(_get(url, 64_000 if manifest else MAX_CATALOG))
    if not manifest:
        return source
    rid = source.pop("id", None)
    file = source.get("files", {}).get("catalog.json", {})
    body = json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
    if (source.get("schema") != "local-ai-registry/release/1" or file.get("schema") != "local-ai-registry/catalog/4"
            or type(file.get("bytes")) is not int or not 1 <= file["bytes"] <= MAX_CATALOG
            or not re.fullmatch(r"[a-f0-9]{64}", str(file.get("sha256")))
            or hashlib.sha256(body).hexdigest() != rid):
        raise ValueError("invalid registry release")
    data = _get(urllib.parse.urljoin(url, "catalog.json?release=" + rid), file["bytes"])
    if len(data) != file.get("bytes") or hashlib.sha256(data).hexdigest() != file.get("sha256"):
        raise ValueError("registry catalog hash mismatch")
    cat = json.loads(data)
    if (cat["schema"] != file["schema"] or len(cat["cards"]) != file["cards"] or len(cat["recipes"]) != file["recipes"]):
        raise ValueError("catalog differs from registry release")
    return cat


def catalog(url=RELEASE_URL):
    """Load a verified release or a direct custom catalog. Recheck after five minutes."""
    if url not in _cache or time.monotonic() >= _cache[url][0]:
        cat = _load(url)
        _cache[url] = (time.monotonic() + 300, cat)
    return _cache[url][1]


def _norm(s):
    s = re.sub(r"\((r|tm)\)", "", s.lower())
    return re.sub(r"geforce|nvidia|amd|radeon|intel|graphics|[^a-z0-9]", "", s)


def _mobile(s):
    return any(m in s for m in ("laptop", "mobile", "maxq"))


def _names(i, c):
    return [_norm(c["name"]), _norm(i)] + list((c.get("match") or {}).get("names") or [])


def _matches(i, c, n):
    mob = _mobile(n)
    return [x for x in _names(i, c) if x and _mobile(x) == mob and x in n]


def detect(cat, gpu, vram=None):
    """The card id for a GPU as the driver names it, and its memory in GB."""
    n = _norm(gpu)
    hits = [(i, c) for i, c in cat["cards"].items()
            if _matches(i, c, n) and (not vram or abs(c["vram_gb"] - vram) <= 2)]
    hits.sort(key=lambda x: (-max(len(y) for y in _matches(*x, n)),
                             abs(x[1]["vram_gb"] - vram) if vram else 0))
    return hits[0][0] if hits else None


def pick(gpu, vram=None, all=False, cat=None):
    """The recommended recipe for a GPU (or None); all=True returns the card's top three."""
    cat = cat or catalog()
    i = detect(cat, gpu, vram)
    if not i:
        return [] if all else None
    rs = [{"key": k, **cat["recipes"][k]} for k in cat["cards"][i]["picks"]]
    return rs if all else (rs[0] if rs else None)


GPU = {"cpu": "", "amd-rocm": "--device /dev/kfd --device /dev/dri", "amd-vulkan": "--device /dev/dri", "intel-xpu": "--device /dev/dri"}


def _q(s):
    return s if re.fullmatch(r"[\w@%+=:,./-]+", s) else "'" + s.replace("'", "'\\''") + "'"  # the same quoting as the JS SDK


def _value(s):
    return '"' + s + '"' if re.fullmatch(r"\$\{[A-Z_][A-Z0-9_]*\}", s) else _q(s)


def _files(w):
    fs = w.get("files") or []
    return "".join(" " + _q(f) for f in (fs if isinstance(fs, list) else [fs]))


def _resources(l):
    r = l.get('resources') or {}
    return ([f"--memory {r['memoryBytes']}"] if r.get('memoryBytes') else []) + ([f"--memory-swap {r['memorySwapBytes']}"] if r.get('memorySwapBytes') else []) + \
        (['--ulimit memlock=-1:-1'] if r.get('memlockUnlimited') else []) + (['--cap-add IPC_LOCK'] if r.get('ipcLock') else [])


def _host_steps(l):
    """A program on the host. One with pinned packages or weights (MLX, oMLX or llama.cpp on Apple silicon) also downloads
    its weights, writes its launcher and raises the GPU wired-memory limit before it starts."""
    env = [f"{k}={_value(v)}" for k, v in (l.get("env") or {}).items()]
    if not l.get("pip") and not l.get("weights"):
        return [{"title": "Install", "code": _install(l["install"])}, {"title": "Start the server", "code": " ".join(env + [_q(c) for c in l["command"]])}]
    out = [{"title": "Install the engine", "code": "python3 -m pip install " + " ".join(_q(x) for x in l["pip"]) if l.get("pip") else _install(l["install"])}]
    if l.get("pip") and re.fullmatch(r"https://\S+\.tar\.gz#sha256=[0-9a-f]{64}", l.get("install") or ""):
        out.append({"title": "Install the native engine", "code": _install(l["install"])})
    if l.get("weights"):
        out.append({"title": "Download the weights", "code": "\n\n".join(
            f"hf download {w['repo']}{_files(w)} \\\n  --revision {w['revision']} \\\n  --local-dir {w['at']}"
            for w in l["weights"])})
    if l.get("config"):
        at = l["config"]["at"]
        mk = f"mkdir -p {at.rsplit('/', 1)[0]}\n" if "/" in at else ""
        out.append({"title": "Write the launcher", "code": f"{mk}cat > {at} <<'EOF'\n{l['config']['text'].rstrip()}\nEOF"})
    if l.get("sysctl"):
        out.append({"title": "Raise the GPU memory limit (resets on reboot)",
                    "code": "\n".join(f"sudo sysctl {k}={v}" for k, v in l["sysctl"].items())})
    run = env + [l["command"][0]] + _pairs(l["command"][1:])
    out.append({"title": "Start the server", "code": " \\\n  ".join(run)})
    return out


def _pairs(a, fmt=_q):
    """Arguments as `--flag value` pairs, one per line."""
    args, i = [], 0
    while i < len(a):
        if a[i].startswith("-") and i + 1 < len(a) and not a[i + 1].startswith("-"):
            args.append(f"{a[i]} {fmt(a[i + 1])}"); i += 2
        else:
            args.append(fmt(a[i])); i += 1
    return args


def steps(r):
    """The steps to run a recipe by hand: download the weights, write the config, start the container."""
    l = r["launch"]
    name = (r.get("key") or r["model"]).split("/")[-1]
    src = f"\n# Full instructions: {l['source']}" if l.get("source") else ""
    out = [{"title": "Set up first", "code": f"# {l['setup']}{src}"}] if l.get("setup") else []
    if l.get("kind") == "host":
        return out + _host_steps(l)
    image = l.get("image")
    if l.get("build"):  # an image built from the source's Dockerfile at a pinned commit
        image = f"local-ai/{name}"
        files = (l["build"].get("dockerfile") or "Dockerfile").split(" + ")
        out.append({"title": "Build the image", "code": "\n".join([_install(f"https://github.com/{l['build']['repo']}/tree/{l['build']['commit']}")] + [f"docker build -t {image} -f {d} ." for d in files])})
    ws = [w for w in (l["weights"] if isinstance(l["weights"], list) else [l["weights"]]) if w and w.get("repo")]
    prepared = f"~/models/{name}-prepared-{image[-12:]}"
    mounts, dl = [], []
    for w in ws:
        d = f"~/models/{w['repo'].split('/')[1]}-{w['revision'][:8]}"
        if w.get("layout") == "hub":
            dl.append(f"hf download {w['repo']}{_files(w)} \\\n  --revision {w['revision']}")
            if "-v ~/.cache/huggingface:/root/.cache/huggingface" not in mounts:  # several hub weights share one cache mount
                mounts.append("-v ~/.cache/huggingface:/root/.cache/huggingface")
        else:
            dl.append(f"hf download {w['repo']}{_files(w)} \\\n  --revision {w['revision']} \\\n  --local-dir {d}")
            mounts.append(f"-v {d}:{w['at']}:ro")
    if dl:
        out.append({"title": "Download the weights", "code": "\n\n".join(dl)})
    if l.get("config"):
        out.append({"title": "Write the server config", "code": f"cat > {name}.yml <<'EOF'\n{l['config']['text'].rstrip()}\nEOF"})
        mounts.append(f"-v $PWD/{name}.yml:{l['config']['at']}:ro")
    e = l.get("entrypoint")
    ep = e if isinstance(e, list) else [e] if e else []
    args = _pairs(ep[1:] + l["args"], _value)
    # Use the per-machine count, including when a legacy profile asked for all GPUs.
    cards = l.get("cards", 1)
    if type(cards) is not int or not 1 <= cards < 2**53:
        raise ValueError("invalid GPU count")
    gpu = GPU.get(l.get("backend"), f"--gpus {cards}")
    flags = [x for x in l.get("flags") or [] if not re.match(r"^\s*(?:--gpus(?:\s|=|$)|gpus\s*:)", x)]
    env = [f"-e {k}={_value(v)}" for k, v in (l.get("env") or {}).items() if k != "NVIDIA_VISIBLE_DEVICES"]
    if l.get("prepare"):
        options = flags + _resources(l) + ([f"--shm-size {l['shm']}"] if l.get('shm') else [])
        options += env
        options += [f"--entrypoint {_q(ep[0])}"] if ep else []
        prep = ["docker run --rm", "" if l['prepare'].get('gpu') is False else gpu, '--user "$(id -u):$(id -g)"', "-e HOME=/tmp"]
        prep += options + [f"-v {prepared}:{l['prepare']['at']}"] + mounts + [image] + [_q(x) for x in ep[1:] + l["prepare"]["args"]]
        out.append({"title": "Prepare the model (first start)", "code": f"mkdir -p {prepared}\n" + " \\\n  ".join(x for x in prep if x)})
        mounts.insert(0, f"-v {prepared}:{l['prepare']['at']}:ro")
        if l['prepare'].get('verifyArgs'):
            out.append({'title': 'Verify the prepared model', 'code': ' '.join(['docker run --rm', '--user "$(id -u):$(id -g)"', '-e HOME=/tmp'] + options + mounts + [image] + [_q(x) for x in ep[1:] + l['prepare']['verifyArgs']])})
    run = ["docker run --rm", gpu, f"-p 8000:{l['port']}"] + flags + _resources(l)
    run += [f"--shm-size {l['shm']}"] if l.get("shm") else []
    run += env + mounts
    run += [f"--entrypoint {_q(ep[0])}"] if ep else []
    m = l.get("machines")
    title = f"Start the server on each of the {m} machines (NODE_RANK 0 to {m - 1})" if m else "Start the server"
    out.append({"title": title, "code": " \\\n  ".join(x for x in run + [image] + args if x)})
    return out


def _install(url):
    """Getting a source: a pinned GitHub tree becomes a clone at that commit."""
    m = re.fullmatch(r"https://github\.com/([\w.-]+)/([\w.-]+)/tree/([0-9a-f]{40})", url)
    if m:
        return f"git clone https://github.com/{m[1]}/{m[2]} && cd {m[2]} && git checkout {m[3]}"
    t = re.fullmatch(r"(https://\S+/([\w.-]+\.tar\.gz))#sha256=([0-9a-f]{64})", url)  # a release archive, checked
    return f"curl -L -o {t[2]} {t[1]}\necho '{t[3]}  {t[2]}' | shasum -a 256 -c\ntar xzf {t[2]}" if t else f"# {url}"


def command(r):
    """All the steps as one shell script."""
    return "\n\n".join(f"# {s['title']}\n{s['code']}" for s in steps(r))


if __name__ == "__main__":
    r = pick(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(command(r) if r else f"no tested recipe for {sys.argv[1]!r} yet: https://local.sybilsolutions.ai")
