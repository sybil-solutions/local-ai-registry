# verify_lfs.py <repo> <rev> <dir> [file ...]: sha256 of each LFS file in the repo tree (or only the listed files) against the hub oid.
import json, sys, hashlib, os, urllib.request
repo, rev, d = sys.argv[1:4]
only = set(sys.argv[4:])
tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"))
bad = n = 0
for f in tree:
    oid = (f.get("lfs") or {}).get("oid")
    if not oid or (only and f["path"] not in only):
        continue
    h = hashlib.sha256()
    with open(os.path.join(d, f["path"]), "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    n += 1
    bad += h.hexdigest() != oid
print(d, n, "LFS files,", bad, "mismatches")
