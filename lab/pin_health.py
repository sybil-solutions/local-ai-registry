#!/usr/bin/env python3
"""Pin health: does every pinned weights revision and image digest still resolve?

    lab/pin_health.py                 # the report; exit 1 when a pin is gone
    lab/pin_health.py --json          # the same, as one JSON object
    lab/pin_health.py --answers f     # replay recorded answers instead of asking the Hub (tests, offline)

A recipe names its weights at a commit and its image by digest. The Hub can rewrite a repository's
history, delete it or make it private, and ghcr.io can drop a package: the recipe then fails at the
user's first `hf download`, with nothing in CI to say so. This reads huggingface.co and ghcr.io
anonymously, names every file that uses a pin that no longer resolves, and exits 1 so a scheduled job
can report it. A pin that answers with a redirect is listed apart: it still resolves, but the repo
name should be updated before the redirect stops working.

Report only: it changes nothing and it is not part of `make check`, so the build stays offline and
deterministic. .github/workflows/pin-health.yml runs it weekly. Standard library only.
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = ", ".join(["application/vnd.oci.image.index.v1+json", "application/vnd.oci.image.manifest.v1+json",
                       "application/vnd.docker.distribution.manifest.list.v2+json",
                       "application/vnd.docker.distribution.manifest.v2+json"])
PIN = re.compile(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}")
IMAGE = re.compile(r"ghcr\.io/([\w.-]+/[\w.-]+?)(?::[\w.-]+)?@sha256:([0-9a-f]{64})")
WHY = {401: "the repo is private or deleted", 404: "the revision is gone (the repo history was rewritten or the repo was deleted)"}


def fetch(url, headers=None, method="GET", timeout=30):
    """(status, Location or None, body bytes). A network failure is status 0; a redirect is not followed, so a moved
    repo can be told from one that resolves in place."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, hdrs, newurl):
            return None  # raise instead of following: the answer itself is the interesting part

    opener = urllib.request.build_opener(NoRedirect())
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "local-ai-pin-health", **(headers or {})})
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, r.headers.get("Location"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Location") if e.headers else None, e.read()
    except OSError as e:
        return 0, None, str(e).encode()


# ----------------------------------------------------------------------------- what is pinned where
def collect(root=ROOT):
    """({weights pin: {files using it}}, {image pin: {files using it}}), from the files that state a pin."""
    reg = root / "registry"
    weights, images = {}, {}

    def note(store, pin, where):
        store.setdefault(pin, set()).add(where)

    for f in sorted(reg.rglob("*.json")):
        where = f.relative_to(root).as_posix()
        text = f.read_text(encoding="utf-8")
        for name, digest in IMAGE.findall(text):
            note(images, f"{name}@sha256:{digest}", where)
        try:
            data = json.loads(text)
        except ValueError:
            continue  # a broken file is lab.py check's business, not this report's

        def visit(v):
            if isinstance(v, dict):
                for k, c in v.items():
                    if k == "weights" and isinstance(c, str) and PIN.fullmatch(c):
                        note(weights, c, where)  # a recipe: repo@commit
                    elif k == "weights" and isinstance(c, list):
                        for w in c:  # a launch: [{repo, revision}]
                            if isinstance(w, dict) and w.get("repo") and w.get("revision"):
                                note(weights, f"{w['repo']}@{w['revision']}", where)
                    elif k == "builds" and isinstance(c, dict):
                        for pin in c:  # models.json: "repo@commit": {format, size_gb}
                            if isinstance(pin, str) and PIN.fullmatch(pin):
                                note(weights, pin, where)
                    else:
                        visit(c)
            elif isinstance(v, list):
                for c in v:
                    visit(c)
        visit(data)
    return weights, images


# ----------------------------------------------------------------------------- resolving a pin
def hub(repo, rev):
    """(status, Location) for one pinned revision: 200 resolves, 3xx moved, 401 private or deleted, 404 gone."""
    url = f"https://huggingface.co/api/models/{repo}" + (f"/revision/{rev}" if rev else "")
    status, location, _ = fetch(url)
    return status, location


def ghcr(name, digest):
    """(status, None) for one image digest, read anonymously."""
    status, _, body = fetch(f"https://ghcr.io/token?scope=repository:{name}:pull")
    if status != 200:
        return status or 0, None
    try:
        token = (json.loads(body or b"{}") or {}).get("token")
    except ValueError:
        token = None
    if not token:
        return 0, None  # no anonymous pull token: private or deleted, or an answer that is not the registry's
    status, _, _ = fetch(f"https://ghcr.io/v2/{name}/manifests/sha256:{digest}", method="HEAD",
                         headers={"Authorization": f"Bearer {token}", "Accept": MANIFESTS})
    return status, None


def probe(pin, kind):
    if kind == "images":
        name, _, digest = pin.partition("@sha256:")
        return ghcr(name, digest)
    repo, _, rev = pin.partition("@")
    return hub(repo, rev)


# ----------------------------------------------------------------------------- the report
def tally(weights, images, resolve):
    """One row per pin the resolver answered: {pin, kind, status, location, files}, sorted by pin within each kind."""
    rows = []
    for kind, pins in (("weights", weights), ("images", images)):
        for pin in sorted(pins):
            status, location = resolve(pin, kind)
            rows.append({"pin": pin, "kind": kind, "status": status, "location": location,
                         "files": sorted(pins[pin])})
    return rows


def report(rows):
    """The markdown report and whether any pin is gone (1 means a pin no longer resolves)."""
    gone = [r for r in rows if r["status"] != 200 and not (300 <= r["status"] < 400)]
    moved = [r for r in rows if 300 <= r["status"] < 400]
    ok = [r for r in rows if r["status"] == 200]
    lines = [f"### Pins: {len(ok)}/{len(rows)} resolve, {len(gone)} gone, {len(moved)} moved", ""]

    def where(r):
        files = ", ".join(r["files"][:6]) + (f" and {len(r['files']) - 6} more" if len(r["files"]) > 6 else "")
        return f"{len(r['files'])} file(s): {files}"

    for title, why, group in (("Gone: the run behind these files cannot be repeated", None, gone),
                              ("Moved: the pin still resolves, update the repo name", "the repo moved", moved)):
        if not group:
            continue
        lines += [f"**{title}**", ""]
        for r in group:
            said = why or WHY.get(r["status"], "the pin does not resolve")
            dest = f" -> {r['location']}" if r.get("location") else ""
            lines.append(f"- `{r['pin']}` HTTP {r['status']}{dest}: {said}. {where(r)}")
        lines.append("")
    if gone:
        lines += ["A gone pin needs a live revision with the same files: re-pin the recipe, or mark it `withdrawn` with the "
                  "reason, then rerun the lab.", ""]
    return "\n".join(lines).rstrip() + "\n", bool(gone)


def answers_from(path):
    """Replay recorded answers: {"weights": {pin: {status, location}}, "images": {pin: {status}}}."""
    recorded = json.loads(Path(path).read_text(encoding="utf-8"))

    def resolve(pin, kind):
        a = (recorded.get(kind) or {}).get(pin)
        if a is None:
            return 0, None
        return int(a.get("status") or 0), a.get("location")
    return resolve


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print the rows as one JSON object instead of markdown")
    ap.add_argument("--answers", help="replay a recorded answer set instead of asking the Hub and ghcr.io")
    ap.add_argument("--root", help="read pins from this directory (default: this repository)")
    a = ap.parse_args(argv)
    weights, images = collect(Path(a.root) if a.root else ROOT)
    rows = tally(weights, images, answers_from(a.answers) if a.answers else probe)
    text, bad = report(rows)
    if a.json:
        print(json.dumps({"pins": len(rows), "gone": [r["pin"] for r in rows if r["status"] != 200 and not 300 <= r["status"] < 400],
                          "moved": [r["pin"] for r in rows if 300 <= r["status"] < 400], "rows": rows}, indent=1))
    else:
        print(text, end="")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
