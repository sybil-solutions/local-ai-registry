#!/usr/bin/env python3
"""The generated files: dist/catalog.json, dist/hardware.json and the plugin's recipes (plugin/v2, plugin/v3).

They are built from registry/ and data/, and they are built on main: a pull request leaves them as they are, so two
pull requests never meet in them. `--check` builds each one from the working tree (so a recipe that breaks the build
fails here) and passes a file that is current, or one that is byte for byte the base's: nothing else can be in them.

    python3 lab/generated.py                 # write them (what `make` does)
    python3 lab/generated.py --check         # current, or as where this branch left the registry's main
    python3 lab/generated.py --check --base <commit>   # CI: the commit the pull request merges into

Without --base the base is found through the remote that is the registry itself (a fork's own main may be older).
A clone with no such remote cannot compare: the files are still built, and CI compares them.

Standard library only."""
import json
import subprocess
import sys
from pathlib import Path

import catalog
import export_plugin
import hardware

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ("sybil-solutions/local-ai-registry", "0xsero/local-ai-registry")  # the repository, and its name before the move


def fresh():
    """Each generated file's text, built from the working tree and from nothing already generated."""
    cat = catalog.build()
    return {"dist/catalog.json": cat, "dist/hardware.json": hardware.text(),
            **{f"plugin/v{v}/recipes.json": export_plugin.build(v, json.loads(cat)) for v in (2, 3)}}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True)


def registry_main(remotes=None):
    """The remote-tracking main of the registry itself, e.g. `origin/main` (`upstream/main` in a fork's clone), or None."""
    lines = remotes if remotes is not None else git("remote", "-v").stdout.decode().splitlines()
    for name, url in (line.split()[:2] for line in lines if len(line.split()) >= 2):
        if url.lower().removesuffix(".git").endswith(REGISTRY) and git("rev-parse", "-q", "--verify", f"{name}/main").returncode == 0:
            return f"{name}/main"
    return None


def default_base():
    """(where this branch left the registry's main, that main's name), or (None, None) in a clone that does not have it."""
    main = registry_main()
    out = git("merge-base", "HEAD", main) if main else None
    return (out.stdout.decode().strip(), main) if out and out.returncode == 0 else (None, None)


def at(base, path):
    """The file's bytes on the base commit, or None when it is not there."""
    out = git("show", f"{base}:{path}")
    return out.stdout if out.returncode == 0 else None


def check(base, built=None, disk=None, at=at, main="origin/main"):
    """One line per file that is neither current nor the base's; empty when all is well."""
    built = built or fresh()
    disk = disk or (lambda path: (ROOT / path).read_bytes() if (ROOT / path).exists() else None)
    bad = []
    for path, text in built.items():
        have = disk(path)
        if have == text.encode("utf-8") or (base and have is not None and have == at(base, path)):
            continue
        bad.append(f"{path} is neither current nor as on main. A pull request leaves the generated files alone "
                   f"(git checkout {main} -- dist plugin); to regenerate them all, run make.")
    return bad


def main(argv):
    if "--check" in argv:
        if "--base" in argv:
            bad = check(argv[argv.index("--base") + 1])
        else:
            base, main = default_base()
            if not base:  # no remote here is the registry: build the files (a broken recipe still fails), CI compares them
                fresh()
                print("generated files: they build; no remote here is the registry, so CI compares them with main")
                return 0
            bad = check(base, main=main)
        print("\n".join(bad) or "generated files: current, or as on main")
        return 1 if bad else 0
    for path, text in fresh().items():
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / path).write_text(text, encoding="utf-8")
        print(f"wrote {path}: {len(text)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
