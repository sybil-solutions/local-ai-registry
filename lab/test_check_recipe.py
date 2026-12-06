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


def recipe(model="qwen3.5-9b", **kw):
    r = {"model": model, "weights": WEIGHTS, "engine": ENGINE, "set": {}, "card": "rtx-3070-ti-8gb",
         "proof": [{"at": "2026-10-20", "on": "vast", "gpu": "RTX 3070 Ti", "gates": "load chat reasoning tools context speed",
                    "tps": 60.0, "prefill": 900, "served": "Qwen3.5-9B-exl3-22ef1303"}]}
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
        out = lab.recipe_path(good, lab.render(good))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text if text is not None else json.dumps(r, separators=(",", ":")) + "\n", encoding="utf-8")
        return out

    def check(self):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            code = lab.cmd_check(None)
        return code, printed.getvalue().splitlines()

    def proven(self, r, ran=None, passed=True, keep=True):
        """The recipe with a lab proof as `try` leaves it: a run record in lab/runs/ and its hash as the proof's log."""
        proof = {k: v for k, v in r["proof"][0].items() if k != "log"}
        run = {"recipe": {k: v for k, v in {**r, **(ran or {})}.items() if k != "proof"}, "passed": passed, "proof": proof}
        text = json.dumps(run, indent=1, ensure_ascii=False)
        if keep:
            (self.root / "lab/runs").mkdir(parents=True, exist_ok=True)
            (self.root / "lab/runs" / f"{r['card']}.{r['model']}.json").write_text(text + "\n", encoding="utf-8")
        return {**r, "proof": [{**proof, "log": lab.record_hash(text)}, *r["proof"][1:]]}

    def test_a_malformed_recipe_is_reported_and_the_rest_is_checked(self):
        self.write(self.proven(recipe()))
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

    def test_a_recipe_with_its_run_record_passes(self):
        self.write(self.proven(recipe()))
        self.assertEqual(self.check(), (0, ["recipes ok: 1"]))

    def test_a_proof_written_by_hand_is_refused(self):
        self.write(recipe())  # gates and numbers, and no run-record hash
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("never by hand", lines[0])

    def test_a_recipe_without_its_run_record_is_refused(self):
        self.write(self.proven(recipe(), keep=False))  # the record stayed on the contributor's machine
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("its run record is not in lab/runs/", lines[0])

    def test_a_proof_accepted_before_records_were_kept_passes(self):
        r = self.proven(recipe(), keep=False)
        self.write(r)
        (self.root / "registry" / lab.RECORD_EXEMPT).write_text(json.dumps({"logs": [r["proof"][0]["log"]]}), encoding="utf-8")
        self.assertEqual(self.check()[0], 0)

    def test_a_listed_proof_whose_record_is_here_leaves_the_list(self):
        r = self.proven(recipe())
        self.write(r)
        (self.root / "registry" / lab.RECORD_EXEMPT).write_text(json.dumps({"logs": [r["proof"][0]["log"]]}), encoding="utf-8")
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("remove", lines[0])

    def test_a_launch_changed_after_the_run_is_refused(self):
        self.write(self.proven(recipe(), ran={"engine": "tabbyapi-exl3@000000000000"}))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("changed after the run", lines[0])

    def test_a_proof_edited_after_the_run_is_refused(self):
        r = self.proven(recipe())
        r["proof"][0]["tps"] = 600.0
        self.write(r)
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("the proof's tps differ from its run record", lines[0])

    def test_a_failed_run_proves_nothing(self):
        self.write(self.proven(recipe(), passed=False))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("did not pass", lines[0])

    def test_a_model_without_a_file_is_refused(self):
        self.write(self.proven(recipe("qwen3.5-9b-mine")))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("has no registry/models/qwen3.5-9b-mine.json", lines[0])

    def test_a_fine_tune_is_not_filed_under_its_base_model(self):
        weights = "someone/Qwen3.5-9B-Abliterated-exl3@" + "a" * 40
        self.assertIn("fine-tune", lab.model_problem("qwen3.5-9b", weights))
        self.assertIsNone(lab.model_problem("qwen3.5-9b", WEIGHTS))
        self.assertIsNone(lab.model_problem("offrail-27b", "sudoingx/Offrail-27B-Uncensored@" + "a" * 40))  # its own model
        self.write(self.proven(recipe(weights=weights)))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("gets its own registry/models/<id>.json", lines[0])

    def test_weights_without_a_build_record_are_refused(self):
        self.write(self.proven(recipe(weights="TheMelonGod/Qwen3.5-9B-exl3@" + "a" * 40)))
        code, lines = self.check()
        self.assertEqual(code, 1)
        self.assertIn("lab.py build", lines[0])


if __name__ == "__main__":
    unittest.main()
