#!/usr/bin/env python3
"""Describe the exact bytes clients install. Build with make, check with make check."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "dist/release.json"
# Public paths relative to the release root (also /api/v2/), and paths in a checkout.
FILES = {
    "catalog.json": "dist/catalog.json",
    "hardware.json": "dist/hardware.json",
    "plugin/v2/recipes.json": "plugin/v2/recipes.json",
    "plugin/v3/recipes.json": "plugin/v3/recipes.json",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(body):
    return json.dumps(body, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def describe(files, policy):
    cat = json.loads(files["catalog.json"])
    # The catalog's existing digest covers its canonical body. Clients verify the
    # file hash below instead of trying to reproduce Python's float spelling.
    if cat.pop("sha256") != digest(canonical(cat)):
        raise ValueError("catalog body hash mismatch")
    stats = {
        "catalog.json": {"schema": cat["schema"], "cards": len(cat["cards"]), "recipes": len(cat["recipes"])},
        "hardware.json": {"records": len(json.loads(files["hardware.json"])["hardware"])},
    }
    for version in (2, 3):
        path = f"plugin/v{version}/recipes.json"
        plugin = json.loads(files[path])
        if plugin["schemaVersion"] != f"omarchy-local-ai/recipes/{version}":
            raise ValueError(f"{path}: wrong plugin schema")
        cards = plugin["hardware"]
        stats[path] = {"schema": plugin["schemaVersion"], "cards": len(cards),
                       "recipes": sum(len(c["recipes"]) for c in cards.values())}
    body = {
        "schema": "local-ai-registry/release/1",
        "policy": {"version": 1, "age_as_of": policy["age_as_of"], "max_age_days": policy["max_age_days"]},
        "files": {name: {"sha256": digest(files[name]), "bytes": len(files[name]), **stats[name]} for name in FILES},
    }
    return {"id": digest(canonical(body)), **body}


def render(root=ROOT):
    files = {name: (root / path).read_bytes() for name, path in FILES.items()}
    policy = json.loads((root / "registry/models.json").read_bytes())
    manifest = describe(files, policy)
    files["release.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii")
    return files


def archive(files, out):
    """Fixed names, ordering, modes, uid/gid and times. No host paths or working tree metadata."""
    with gzip.GzipFile(fileobj=out, filename="", mode="wb", mtime=0, compresslevel=9) as stream:
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name, data in sorted(files.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="fail if the release manifest is missing or stale")
    modes.add_argument("--archive", type=Path, help="package the checked release for offline or self-hosted use")
    args = parser.parse_args()
    files = render()
    path = ROOT / MANIFEST
    if args.check or args.archive:
        if not path.is_file() or path.read_bytes() != files["release.json"]:
            raise SystemExit(f"{MANIFEST} is missing or stale. Run make.")
    else:
        path.write_bytes(files["release.json"])
    if args.archive:
        with args.archive.open("wb") as out:
            archive(files, out)
    manifest = json.loads(files["release.json"])
    cat = manifest["files"]["catalog.json"]
    print(f"release {manifest['id']} ({cat['cards']} cards, {cat['recipes']} recipes)")


if __name__ == "__main__":
    main()
