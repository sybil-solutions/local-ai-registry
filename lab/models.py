#!/usr/bin/env python3
"""The registry's models and builds, one file each, so two pull requests never edit the same file.

    registry/families.json                    family order (the catalog's and the site's) and max_age_days
    registry/models/<id>.json                 a model: family, name, release date, what it is for
    registry/builds/<org>/<repo>@<rev>.json   a build (weights pinned to a revision): its format and size in GB

`load()` gives them as one object: {"families", "max_age_days", "models", "builds"}. `lab.py try` writes the build
of a passing run by itself (`build_from_hub`); a model is written once, by hand, from the example in CONTRIBUTING.md.

    python3 lab/models.py      # a branch older than the split: move what its registry/models.json adds into files

Standard library only."""
import datetime as dt
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "registry"
MODEL_ID = r"[a-z0-9][a-z0-9.-]*"
WEIGHTS = r"[\w.-]+/[\w.-]+@[0-9a-f]{40}"
MODEL_KEYS = {"family", "name", "released", "reasoning", "vision", "about"}  # every model states these
MODEL_MORE = {"hf", "good_for", "logo", "aa", "diffusion"}


def model_path(model, reg=None):
    return (reg or REG) / "models" / f"{model}.json"


def build_path(weights, reg=None):
    return (reg or REG) / "builds" / f"{weights}.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load(reg=None):
    """Every model and build, as the one object the catalog and the plugin export read."""
    reg = reg or REG
    head = read(reg / "families.json") if (reg / "families.json").exists() else {"families": [], "max_age_days": 0}
    models = {f.stem: read(f) for f in sorted((reg / "models").glob("*.json"))}
    builds = {f.relative_to(reg / "builds").as_posix()[:-len(".json")]: read(f) for f in sorted((reg / "builds").glob("*/*.json"))}
    return {**head, "models": models, "builds": builds}


def problems(reg=None):
    """What is wrong with the model and build files, one line each."""
    reg = reg or REG
    bad = []
    if (reg / "models.json").exists():
        bad.append("registry/models.json: models and builds are one file each now; run python3 lab/models.py to move this file's entries")
    families = (read(reg / "families.json") if (reg / "families.json").exists() else {}).get("families", [])
    for f in sorted((reg / "models").glob("*")):
        name = f"registry/models/{f.name}"
        try:
            m = read(f)
            assert f.suffix == ".json" and re.fullmatch(MODEL_ID, f.stem), "the file name is <model id>.json: lower-case letters, digits, dots and dashes"
            assert isinstance(m, dict) and MODEL_KEYS <= set(m), f"needs {', '.join(sorted(MODEL_KEYS - set(m if isinstance(m, dict) else ())))}"
            assert set(m) <= MODEL_KEYS | MODEL_MORE, f"unknown field {', '.join(sorted(set(m) - MODEL_KEYS - MODEL_MORE))}"
            assert m["family"] in families, f"family {m['family']!r} is not in registry/families.json"
            dt.date.fromisoformat(m["released"])
            assert isinstance(m["name"], str) and m["name"] and isinstance(m["about"], str) and m["about"], "name and about are text"
            assert isinstance(m["reasoning"], bool) and isinstance(m["vision"], bool), "reasoning and vision are true or false"
        except (AssertionError, ValueError, TypeError) as e:
            bad.append(f"{name}: {e}")
    for f in sorted((reg / "builds").rglob("*")):
        if f.is_dir():
            continue
        name = f"registry/builds/{f.relative_to(reg / 'builds').as_posix()}"
        try:
            b = read(f)
            assert f.suffix == ".json" and re.fullmatch(WEIGHTS, name[len("registry/builds/"):-len(".json")]), "the path is builds/<org>/<repo>@<40-hex revision>.json"
            assert isinstance(b, dict) and "format" in b and set(b) <= {"format", "size_gb"}, "a build is {format, size_gb}"
            assert isinstance(b["format"], str) and b["format"], "format is text, e.g. GGUF · Q4_K_M"
            size = b.get("size_gb", 1)  # one old build spans several sizes and states none
            assert isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0, "size_gb is the download in GB"
        except (AssertionError, ValueError, TypeError) as e:
            bad.append(f"{name}: {e}")
    return bad


# ----------------------------------------------------------------------------- a build, from the Hub
QUANT = re.compile(r"(?<![A-Za-z0-9])((?:UD-)?I?Q\d[A-Z0-9_]*|BF16|F16)(?![A-Za-z0-9])")


def guess_format(text, files=()):
    """A build's format line from its repository, launch name and files: `GGUF · UD-Q4_K_XL`, `EXL3 · 4 bpw`,
    `MLX · 4-bit`, `NVFP4`. `lab.py try --format` states it when this guess is not the whole story."""
    names = [f for f in files if not re.search(r"(^|/)(mmproj|dspark|mtp-|engram)|dflash", f, re.I)] or list(files)
    low = text.lower()
    if any(f.lower().endswith(".gguf") for f in files) or "gguf" in low:
        q = next((m.group(1) for f in names for m in [QUANT.search(f.rsplit("/", 1)[-1])] if m), None)
        return f"GGUF · {q}" if q else "GGUF"
    bpw = re.search(r"(\d+(?:\.\d+)?)[-_ ]?bpw", low)
    if "exl3" in low or "exl2" in low:
        return ("EXL3" if "exl3" in low else "EXL2") + (f" · {bpw.group(1)} bpw" if bpw else "")
    if "mlx" in low or re.search(r"\boq\d", low):
        bits = re.search(r"(\d+)[-_ ]?bit", low)
        return "MLX" + (f" · {bits.group(1)}-bit" if bits else "")
    for token, label in (("nvfp4", "NVFP4"), ("awq", "AWQ"), ("gptq", "GPTQ"), ("fp8", "FP8"), ("autoround", "AutoRound")):
        if token in low:
            return label
    return "safetensors"


def hub_tree(repo, revision):
    """Every file of a repository at a revision: [{path, size}], from the Hugging Face API."""
    url, out = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true&limit=1000", []
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "local-ai-lab"}), timeout=60) as r:
            out += [x for x in json.load(r) if x.get("type") == "file"]
            nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = nxt.group(1) if nxt else None
    return out


def wanted(files):
    """A launch's `files` (a list, or a comma-separated line) as a set; empty means the whole repository."""
    return {f.strip() for f in (files.split(",") if isinstance(files, str) else files or []) if f.strip()}


def build_from_hub(weights, files=None, hint="", fmt=None, tree=None):
    """The build record of pinned weights: the size of the files the launch downloads, and the format line."""
    repo, revision = weights.split("@")
    want = wanted(files)
    listed = [x for x in (tree or hub_tree)(repo, revision) if not want or x["path"] in want]
    missing = want - {x["path"] for x in listed}
    if missing or not listed:
        raise ValueError(f"{weights} has no file {', '.join(sorted(missing)) or 'at all'}")
    size = sum(x.get("size") or 0 for x in listed) / 1e9
    return {"format": fmt or guess_format(f"{repo} {hint}", [x["path"] for x in listed] if want else []), "size_gb": round(size, 3)}


def merge_build(old, new):
    """One pin, several recipes (a GGUF repository whose launches each take another quant): the format names each
    quant in use and the size is the largest download, so no recipe of the pin needs more."""
    if not old:
        return new
    fmt, head = old["format"], "GGUF · "
    if fmt.startswith(head) and new["format"].startswith(head) and new["format"][len(head):] not in fmt[len(head):].split(", "):
        fmt = f"{fmt}, {new['format'][len(head):]}"
    return {"format": fmt, "size_gb": max(old.get("size_gb") or 0, new["size_gb"])}


# ----------------------------------------------------------------------------- a branch older than the split
def migrate(reg=None):
    """Move what an old registry/models.json adds into one file per model and per build, and remove it."""
    reg = reg or REG
    old = reg / "models.json"
    if not old.exists():
        return "nothing to move: registry/models.json is gone, models and builds are one file each"
    meta = read(old)
    made = []
    for key, value in (meta.get("models") or {}).items():
        if not model_path(key, reg).exists():
            write(model_path(key, reg), value)
            made.append(model_path(key, reg))
    for key, value in (meta.get("builds") or {}).items():
        if not build_path(key, reg).exists():
            write(build_path(key, reg), value)
            made.append(build_path(key, reg))
    head = read(reg / "families.json") if (reg / "families.json").exists() else {"families": [], "max_age_days": meta.get("max_age_days", 240)}
    new = [f for f in meta.get("families", []) if f not in head["families"]]
    if new or not (reg / "families.json").exists():
        write(reg / "families.json", {**head, "families": head["families"] + new})
        made.append(reg / "families.json")
    old.unlink()
    return "\n".join([f"wrote {p.relative_to(reg.parent).as_posix()}" for p in made] + ["removed registry/models.json"])


if __name__ == "__main__":
    print(migrate())
    sys.exit(0)
