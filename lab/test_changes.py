import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import changes
import lab


def fixture():
    launch = {"image": "example.invalid/fixture@sha256:" + "a" * 64, "args": ["serve"]}
    row = {"launch": launch, "proof": [{"launch_sha256": lab.launch_hash(launch), "tps": lab.MIN_TPS, "gates": " ".join(lab.GATES)}]}
    return {"cards": {"gpu": {"setups": [{"cards": 1, "machines": 1, "picks": ["a"]}]}},
            "recipes": {"a": row, "b": copy.deepcopy(row)}}


class ChangeTest(unittest.TestCase):
    def test_source_only_claims_are_checked_even_outside_the_published_catalog(self):
        row = fixture()["recipes"]["a"]
        row["proof"][0]["gates"] = "load"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = "registry/recipes/gpu/a.json"
            (root / path).parent.mkdir(parents=True)
            with (patch.multiple(lab, ROOT=root, RECIPES=root / "registry/recipes", render=lambda r: r["launch"]),
                  patch("changes.subprocess.check_output", return_value=path.encode() + b"\0")):
                (root / path).write_bytes(json.dumps(row).encode())
                self.assertIn("missing a required gate", next(changes.outside_catalog("base", {})))
                self.assertFalse(list(changes.outside_catalog("base", {"gpu/a": row})))
                row["proof"][0]["withdrawn"] = True
                (root / path).write_bytes(json.dumps(row).encode())
                self.assertFalse(list(changes.outside_catalog("base", {})))

    def test_existing_evidence_is_preserved_but_cannot_be_promoted_unchecked(self):
        old = fixture()
        del old["recipes"]["b"]["proof"][0]["launch_sha256"]
        self.assertFalse(changes.review(old, old)[1])
        new = copy.deepcopy(old)
        new["cards"]["gpu"]["setups"][0]["picks"] = ["b"]
        lines, errors = changes.review(old, new)
        self.assertIn("a -> b", lines[-1])
        self.assertIn("match the complete rendered launch", errors[0])

    def test_shared_profile_change_requires_matching_proof(self):
        old, new = fixture(), fixture()
        row = new["recipes"]["b"]
        row["launch"]["args"].append("--new")
        self.assertTrue(changes.review(old, new)[1])
        row["proof"][0]["launch_sha256"] = lab.launch_hash(row["launch"])
        self.assertFalse(changes.review(old, new)[1])

    def test_pins_are_checked_for_reported_entries_and_lab_speed_must_pass(self):
        row = fixture()["recipes"]["a"]
        for speed in [None, 0, False, lab.MIN_TPS - 1, float("nan")]:
            row["proof"][0]["tps"] = speed
            self.assertIn("measurement", changes.problem(row))
        row["proof"] = [{"reported": True, "failed": "speed"}]
        self.assertIsNone(changes.problem(row))
        self.assertIn("failed gate", changes.problem(row, promoted=True))
        row["launch"]["image"] = "example.invalid/fixture:latest"
        self.assertIn("immutable", changes.problem(row))
        row["launch"]["image"] = None
        self.assertIn("pinned build", changes.problem(row))
        row["launch"]["build"] = {"commit": "f" * 40}
        self.assertIsNone(changes.problem(row))
        row["launch"] = {"kind": "host"}
        self.assertIsNone(changes.problem(row))
