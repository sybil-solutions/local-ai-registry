"""A malformed recipe is one bad recipe: the check reports it and goes on with the rest."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab


WEIGHTS = "TheMelonGod/Qwen3.5-9B-exl3@22ef1303062e0f6d0b282440f8c1f685947f4938"
ENGINE = "tabbyapi-exl3@0f83e6198dc3"
LOG = "sha256:0123456789abcdef"
PROOF = {"at": "2026-10-20", "on": "vast", "gpu": "RTX 3070 Ti", "gates": "load chat reasoning tools context speed",
         "tps": 60.0, "prefill": 900, "served": "Qwen3.5-9B-exl3-22ef1303", "log": LOG}


def recipe(model="qwen3.5-9b", **kw):
    r = {"model": model, "weights": WEIGHTS, "engine": ENGINE, "set": {}, "card": "rtx-3070-ti-8gb",
         "proof": [dict(PROOF)]}
    r.update(kw)
    return r


class CheckRecipeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.recipes = self.root / "registry/recipes"
        self.recipes.mkdir(parents=True)
        patcher = patch.multiple(lab, RECIPES=self.recipes, ROOT=self.root, RUNS=self.root / "lab/runs")
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, r, text=None):
        good = {**r, "set": {}} if not isinstance(r.get("set"), dict) else r
        p = good.get("proof") or [None]
        body = r
        if isinstance(p[0], dict) and isinstance(p[0].get("gates"), str):
            # a lab proof binds the launch it accepted; a test that forges the hash passes its own value
            body = {**r, "proof": [{"log": LOG, "launch_sha256": lab.launch_hash(lab.render(good)), **p[0]}]}
        out = lab.recipe_path(good, lab.render(good))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text if text is not None else json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8")
        return out

    def check(self):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            code = lab.cmd_check(None)
        return code, printed.getvalue().splitlines()

    def test_a_malformed_recipe_is_reported_and_the_rest_is_checked(self):
        self.write(recipe())
        self.write(recipe("qwen3.8-27b", proof=[]))
        self.write(recipe("gemma-4-12b", proof=[None]))
        self.write(recipe("qwen3.6-35b", proof=[{"gates": 5}]))
        self.write(recipe("qwen3.8-flash-next", set="ctx=1"))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(len(lines), 4)  # one line per bad recipe, and the good one is not among them
        self.assertTrue(all("qwen3.5-9b" not in line for line in lines))

    def test_a_recipe_that_is_not_json_is_reported(self):
        self.write(recipe(), text="{not json\n")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(len(lines), 1)
        self.assertIn("not a JSON recipe", lines[0])

    def test_a_window_raised_after_the_run_is_rejected(self):
        # #334 (a): the proof was the 64k run; the recipe now claims 256k and the file name follows the window
        old = self.write(recipe())
        proven = json.loads(old.read_text(encoding="utf-8"))
        old.unlink()
        changed = {**proven, "set": {"ctx": 262144}}
        new = lab.recipe_path(changed, lab.render(changed))
        new.write_text(json.dumps(changed), encoding="utf-8")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("changed since the proof", lines[0])

    def test_a_proof_under_the_decode_floor_is_rejected(self):
        # #334 (b): the README's rule is 15 tok/s or more, and check now compares the number the proof claims
        self.write(recipe(proof=[{**PROOF, "tps": 1.0}]))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn(f"{lab.MIN_TPS:g} tok/s floor", lines[0])

    def test_a_lab_proof_without_its_evidence_hash_is_rejected(self):
        self.write(recipe(proof=[{**PROOF, "log": None}]))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("run evidence", lines[0])

    def test_an_invented_launch_hash_is_rejected(self):
        # #334 (b): a written proof cannot name a run that never happened
        self.write(recipe(proof=[{**PROOF, "launch_sha256": "0" * 64}]))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("changed since the proof", lines[0])

    def test_a_proof_with_no_binding_is_rejected(self):
        out = self.write(recipe())
        written = json.loads(out.read_text(encoding="utf-8"))
        written["proof"][0].pop("launch_sha256")
        out.write_text(json.dumps(written), encoding="utf-8")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("binds what it accepted", lines[0])

    def bind(self, baseline=None, unbound=None):
        f = self.root / "registry" / lab.PROOF_BIND
        f.write_text(json.dumps({"why": "test", "baseline": baseline or {}, "unbound": unbound or {}}), encoding="utf-8")

    def test_a_proof_written_before_the_hash_binds_the_recipe_fields(self):
        # a 2026-09 proof predates launch_sha256: the shipped recipe fields stand in for it
        r = recipe(proof=[{**PROOF, "at": "2026-09-30"}])
        out = lab.recipe_path(r, lab.render(r))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r), encoding="utf-8")
        self.bind(baseline={out.relative_to(self.recipes).as_posix(): lab.recipe_hash(r)})
        self.assertEqual(self.check(), (0, ["recipes ok: 1"]))

    def test_a_recipe_edited_after_a_proof_without_the_hash_is_rejected(self):
        # the context window raised under a proof written before launch_sha256, the file renamed to match
        r = recipe(proof=[{**PROOF, "at": "2026-09-30"}])
        out = lab.recipe_path(r, lab.render(r))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r), encoding="utf-8")
        self.bind(baseline={out.relative_to(self.recipes).as_posix(): lab.recipe_hash(r)})
        out.unlink()
        changed = {**r, "set": {"ctx": 262144}}
        lab.recipe_path(changed, lab.render(changed)).write_text(json.dumps(changed), encoding="utf-8")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertEqual(len(lines), 2)  # the baseline entry names a file that is gone, and the new file has no binding

    def test_a_baseline_recipe_changed_in_place_is_rejected(self):
        r = recipe(proof=[{**PROOF, "at": "2026-09-30"}])
        out = lab.recipe_path(r, lab.render(r))
        out.parent.mkdir(parents=True, exist_ok=True)
        self.bind(baseline={out.relative_to(self.recipes).as_posix(): lab.recipe_hash(r)})
        out.write_text(json.dumps({**r, "weights": "TheMelonGod/Other@22ef1303062e0f6d0b282440f8c1f685947f4938"}), encoding="utf-8")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("changed since its proof", lines[0])

    def test_a_listed_recipe_keeps_a_proof_its_launch_moved_under(self):
        out = self.write(recipe(proof=[{**PROOF, "launch_sha256": "0" * 64}]))
        self.bind(unbound={out.relative_to(self.recipes).as_posix(): "the launch was fixed after the proof"})
        code, lines = self.check()
        self.assertEqual((code, lines), (0, ["recipes ok: 1"]))

    def test_a_listed_recipe_that_binds_again_must_leave_the_list(self):
        out = self.write(recipe())
        self.bind(unbound={out.relative_to(self.recipes).as_posix(): "stale entry"})
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("remove it from the list", lines[0])

    def test_a_baselined_recipe_that_writes_its_own_hash_must_leave_the_list(self):
        out = self.write(recipe())
        self.bind(baseline={out.relative_to(self.recipes).as_posix(): lab.recipe_hash(recipe())})
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("remove it from the list", lines[0])

    def test_the_list_cannot_name_a_recipe_that_is_not_there(self):
        self.write(recipe())
        self.bind(unbound={"nvidia/rtx-3070-ti-8gb/gone.json": "stale entry"})
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("do not exist", lines[0])


if __name__ == "__main__":
    unittest.main()
