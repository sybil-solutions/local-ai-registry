#!/usr/bin/env python3
"""Read-only deployment check against the checked-out release. No GPU or credentials required."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import release

SITE = "https://local.sybilsolutions.ai"
# These cards differed across the site and raw catalog during the original incident.
SAMPLES = ("rtx-3060-12gb", "rtx-5080-16gb", "rtx-3090-24gb")


class Drift(Exception):
    pass


def fetch(url):
    req = Request(url, headers={"User-Agent": "local-ai-registry-check/1", "Cache-Control": "no-cache"})
    try:
        with urlopen(req, timeout=15) as response:
            data = response.read(64_000_001)
    except OSError as e:
        raise Drift(f"{url}: {e}") from e
    if len(data) > 64_000_000:
        raise Drift(f"{url}: response too large")
    return data


def parsed(data, url):
    try:
        return json.loads(data)
    except ValueError as e:
        raise Drift(f"{url}: invalid JSON") from e


def check_bytes(url, expected, get):
    data = get(url)
    if data != expected:
        raise Drift(f"{url}: expected SHA-256 {release.digest(expected)}, got {release.digest(data)}")


def check_api(base, files, get=fetch, *, all_cards=False):
    """Check public URLs and rendered choices, including the no-single-card case."""
    rid = json.loads(files["release.json"])["id"]
    cat = json.loads(files["catalog.json"])
    for name in ("release.json", *release.FILES):
        check_bytes(f"{base}/{name}", files[name], get)

    url = f"{base}/cards-index.json"
    cards = {key: {k: row[k] for k in ("name", "vram_gb", "match") if k in row} for key, row in cat["cards"].items()}
    if parsed(get(url), url) != {"release": rid, "cards": cards}:
        raise Drift(f"{url}: detection index differs from {rid}")

    if not cards:
        raise Drift("no cards to test")

    def check_card(key):
        row = dict(cat["cards"][key])
        recipes = [{"key": k, **cat["recipes"][k]} for k in row.pop("picks")]
        url = f"{base}/gpus/{key}.json"
        if parsed(get(url), url) != {"id": key, "release": rid, **row, "recipes": recipes}:
            raise Drift(f"{url}: card or recipes differ from {rid}")
        gpu = {"id": key, "name": row["name"], "vram_gb": row["vram_gb"]}
        query = urlencode({"gpu": gpu["name"], "vram": gpu["vram_gb"]})
        url = f"{base}/pick?{query}"
        expected = {"release": rid, "gpu": gpu, "recipe": recipes[0] if recipes else None, "alternatives": recipes[1:]}
        if parsed(get(url), url) != expected:
            raise Drift(f"{url}: {key} picks differ from {rid}")

    if all_cards:
        # Bound concurrent requests even as the catalog grows. Consume the
        # iterator so failures on any worker reach the caller.
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check_card, cards))
        return list(cards)
    samples = [key for key in SAMPLES if key in cards] or list(cards)[:3]
    empty = next((key for key, row in cat["cards"].items() if not row["picks"]), None)
    if empty and empty not in samples:
        samples.append(empty)
    for key in samples:
        check_card(key)
    return samples


def check(files, site, raw=None, get=fetch, *, all_cards=False):
    if raw:
        for name, path in {"release.json": release.MANIFEST, **release.FILES}.items():
            check_bytes(f"{raw}/{path}", files[name], get)
    samples = check_api(f"{site}/api/v2", files, get, all_cards=all_cards)
    rid = json.loads(files["release.json"])["id"]
    if rid.encode("ascii") not in get(f"{site}/hardware/"):
        raise Drift(f"{site}/hardware/: HTML missing release {rid}")
    coverage = f"all {len(samples)} cards and picks" if all_cards else ", ".join(samples)
    print(f"{site} serves {rid}. Verified {coverage} and all release files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", default=SITE, help="site root, including preview deployments")
    parser.add_argument("--raw", help="also check a raw Git mirror at this base URL")
    parser.add_argument("--all-cards", action="store_true", help="verify every GPU file and pick response")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    if args.attempts < 1 or args.interval < 0:
        parser.error("use positive attempts and a nonnegative interval")
    files = release.render()
    if (release.ROOT / release.MANIFEST).read_bytes() != files["release.json"]:
        sys.exit("Local release is stale. Run make.")
    print("Checking release", json.loads(files["release.json"])["id"], flush=True)
    for attempt in range(1, args.attempts + 1):
        try:
            check(files, args.site.rstrip("/"), args.raw.rstrip("/") if args.raw else None, all_cards=args.all_cards)
            return
        except Drift as e:
            print(f"Attempt {attempt}/{args.attempts}: {e}", file=sys.stderr)
            if attempt == args.attempts:
                sys.exit(1)
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
