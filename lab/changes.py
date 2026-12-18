#!/usr/bin/env python3
"""Review the rendered changes against the merge base, including effects of shared profiles."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess

import lab
import release


def leaders(catalog):
    return {(card, s["cards"], s["machines"]): s["picks"][0]
            for card, c in catalog["cards"].items() for s in c["setups"] if s["picks"]}


def problem(recipe, promoted=False):
    """Existing historical entries may remain. A changed launch needs current evidence."""
    launch, proof = recipe["launch"], recipe["proof"][0]
    image = launch.get("image")
    if image and not re.fullmatch(r"[^@]+@sha256:[0-9a-f]{64}", image):
        return "image has no immutable digest"
    if not image and launch.get("kind") != "host" and not re.fullmatch(r"[0-9a-f]{40}", (launch.get("build") or {}).get("commit", "")):
        return "container has neither a pinned image nor a pinned build"
    if promoted and proof.get("failed"):
        return "a failed gate cannot lead a setup"
    if proof.get("legacy") or proof.get("reported"):
        return None  # these make no lab acceptance claim
    if proof.get("launch_sha256") != lab.launch_hash(launch):
        return "lab proof must match the complete rendered launch"
    tps = proof.get("tps")
    if proof.get("failed") or type(tps) not in (int, float) or not math.isfinite(tps) or tps < lab.MIN_TPS:
        return "lab proof records a failure or has no passing decode measurement"
    return None


def review(before, after):
    old, new = before["recipes"], after["recipes"]
    changes = {key for key, row in new.items() if key not in old or
               release.canonical(row) != release.canonical(old[key])}
    previous, current = leaders(before), leaders(after)
    moved = sorted(setup for setup in previous.keys() | current.keys() if previous.get(setup) != current.get(setup))
    promoted = {current[s] for s in moved if s in current}
    errors = [f"{key}: {reason}" for key in sorted(changes | promoted) if (reason := problem(new[key], key in promoted))]
    added = len(new.keys() - old.keys())
    lines = [f"Recipes: {added} added, {len(changes) - added} changed, {len(old.keys() - new.keys())} removed.",
             f"Changed first picks: {len(moved)}."]
    for setup in moved:
        card, cards, machines = setup
        lines.append(f"{card} ({cards} cards x {machines} machines): "
                     f"{previous.get(setup, 'none')} -> {current.get(setup, 'none')}")
    return lines, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    args = parser.parse_args()
    base = subprocess.check_output(["git", "show", f"{args.base}:dist/catalog.json"], cwd=lab.ROOT)
    head = (lab.ROOT / "dist/catalog.json").read_bytes()
    lines, errors = review(json.loads(base), json.loads(head))
    lines.insert(0, f"Catalog: {len(head):,} bytes ({len(head)-len(base):+,}).")
    print("\n".join(lines + errors))
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        # Indent dynamic text as code. Recipe names are supplied by the contributor.
        with Path(summary).open("a", encoding="utf-8") as out:
            print("### Registry changes\n", file=out)
            for line in lines + errors:
                for part in line.splitlines():
                    print(f"    {part}", file=out)
    if errors:
        raise SystemExit(f"{len(errors)} changed or promoted recipes need attention")


if __name__ == "__main__":
    main()
