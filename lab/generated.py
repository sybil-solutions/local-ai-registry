#!/usr/bin/env python3
"""The generated files: dist/catalog.json, dist/hardware.json and the plugin's recipes (plugin/v2, plugin/v3).

They are built from registry/ and data/, and they are built on main: a pull request leaves them as they are, so two
pull requests never meet in them. `--check` builds each one from the working tree (so a recipe that breaks the build
fails here) and passes a file that is current, or one that is byte for byte the base's: nothing else can be in them.

    python3 lab/generated.py                 # write them (what `make` does)
    python3 lab/generated.py --check         # current, or as on the base (the merge base with origin/main)
    python3 lab/generated.py --check --base <commit>

Standard library only."""
import json
import subprocess
import sys
from pathlib import Path

import catalog
import export_plugin
import hardware

ROOT = Path(__file__).resolve().parent.parent


def fresh():
    """Each generated file's text, built from the working tree and from nothing already generated."""
    cat = catalog.build()
    return {"dist/catalog.json": cat, "dist/hardware.json": hardware.text(),
            **{f"plugin/v{v}/recipes.json": export_plugin.build(v, json.loads(cat)) for v in (2, 3)}}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True)


def default_base():
    """Where this branch left main, or None outside a clone that knows origin/main."""
    out = git("merge-base", "HEAD", "origin/main")
    return out.stdout.decode().strip() if out.returncode == 0 else None


def at(base, path):
    """The file's bytes on the base commit, or None when it is not there."""
    out = git("show", f"{base}:{path}")
    return out.stdout if out.returncode == 0 else None


def check(base, built=None, disk=None, at=at):
    """One line per file that is neither current nor the base's; empty when all is well."""
    built = built or fresh()
    disk = disk or (lambda path: (ROOT / path).read_bytes() if (ROOT / path).exists() else None)
    bad = []
    for path, text in built.items():
        have = disk(path)
        if have == text.encode("utf-8") or (base and have is not None and have == at(base, path)):
            continue
        bad.append(f"{path} is neither current nor as on main. A pull request leaves the generated files alone "
                   f"(git checkout origin/main -- dist plugin); to regenerate them all, run make.")
    return bad


def main(argv):
    if "--check" in argv:
        base = argv[argv.index("--base") + 1] if "--base" in argv else default_base()
        bad = check(base)
        print("\n".join(bad) or f"generated files: current, or as on {base[:12] if base else 'main'}")
        return 1 if bad else 0
    for path, text in fresh().items():
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / path).write_text(text, encoding="utf-8")
        print(f"wrote {path}: {len(text)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
