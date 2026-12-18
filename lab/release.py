#!/usr/bin/env python3
"""Describe the exact bytes clients install. Build with make, check with make check."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "dist/release.json"
# Public paths relative to the release root (also /api/v2/), and paths in a checkout.
FILES = {
    "catalog.json": "dist/catalog.json",
    "hardware.json": "dist/hardware.json",
    "plugin/v2/recipes.json": "plugin/v2/recipes.json",
    "plugin/v3/recipes.json": "plugin/v3/recipes.json",
}
# Keep an explicit allowlist. A checkout can hold local runs, large builds and
# machine-specific configuration that must never travel with the server.
SERVER_SOURCES = (
    "LICENSE",
    "site/scripts/serve.mjs", "site/scripts/release.mjs", "site/functions/api/v2/pick.ts",
    "sdk/js/index.js", "sdk/js/index.d.ts", "sdk/js/detect.js", "sdk/js/package.json",
    "sdk/python/local_ai_registry.py",
)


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


def server_archive(files, out, root=ROOT):
    """Package the production API and both SDKs with the same verified release."""
    entries = {name: (root / name).read_bytes() for name in SERVER_SOURCES}
    entries.update({source: files[name] for name, source in FILES.items()})
    entries[MANIFEST] = files["release.json"]
    entries["README.md"] = (root / "docs/standalone.md").read_bytes()
    entries["package.json"] = b'{"private":true,"type":"module","scripts":{"start":"node server.mjs"}}\n'
    entries["server.mjs"] = b'import "./site/scripts/serve.mjs";\n'
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in sorted(entries.items()):
            entry = zipfile.ZipInfo("local-ai-server/" + name)  # fixed ZIP epoch
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the release manifest is missing or stale")
    parser.add_argument("--archive", type=Path, help="package the checked data for offline use")
    parser.add_argument("--server-zip", type=Path, help="package a runnable server and the checked data")
    args = parser.parse_args()
    if args.check and (args.archive or args.server_zip):
        parser.error("--check cannot write archives")
    if args.archive and args.server_zip and args.archive.resolve() == args.server_zip.resolve():
        parser.error("use different paths for the data and the server")
    files = render()
    path = ROOT / MANIFEST
    if args.check or args.archive or args.server_zip:
        if not path.is_file() or path.read_bytes() != files["release.json"]:
            raise SystemExit(f"{MANIFEST} is missing or stale. Run make.")
    else:
        path.write_bytes(files["release.json"])
    if args.archive:
        with args.archive.open("wb") as out:
            archive(files, out)
    if args.server_zip:
        with args.server_zip.open("wb") as out:
            server_archive(files, out)
    manifest = json.loads(files["release.json"])
    cat = manifest["files"]["catalog.json"]
    print(f"release {manifest['id']} ({cat['cards']} cards, {cat['recipes']} recipes)")


if __name__ == "__main__":
    main()
