"""What a pull request would be refused for is said before the run, and a passing run leaves the whole submission."""
import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import image_trust
import lab

WEIGHTS = "TheMelonGod/Qwen3.5-9B-exl3@22ef1303062e0f6d0b282440f8c1f685947f4938"
ENGINE = "tabbyapi-exl3@0f83e6198dc3"
FROZEN = "tabbyapi-qwen3.8-27b-exl3-3bpw-128k"


class TryPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reg = self.root / "registry"
        # the real engines, launches, cards and models; recipes, runs and builds in a temporary registry
        patcher = patch.multiple(lab, RECIPES=self.reg / "recipes", ROOT=self.root, RUNS=self.root / "lab/runs")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.run_started = patch.object(lab, "_run_and_record", side_effect=AssertionError("the run must not start"))

    def args(self, **kw):
        given = dict(weights=WEIGHTS, model="qwen3.5-9b", engine=ENGINE, card="rtx-3070-ti-8gb", set=[], on="endpoint",
                     endpoint="http://127.0.0.1:1", gpu="RTX 3070 Ti", proxy_gpu=None, proxy_vram=None, dry_run=False)
        given.update(kw)
        return argparse.Namespace(**given)

    def refused(self, **kw):
        with self.run_started, self.assertRaises(SystemExit) as raised:
            lab.cmd_try(self.args(**kw))
        return str(raised.exception)

    def test_an_endpoint_run_needs_the_endpoint(self):
        self.assertIn("--on endpoint needs --endpoint", self.refused(endpoint=None))

    def test_a_model_without_a_file_is_refused_before_the_run(self):
        self.assertIn("has no registry/models/qwen3.5-9b-mine.json", self.refused(model="qwen3.5-9b-mine"))

    def test_a_fine_tune_under_its_base_model_is_refused_before_the_run(self):
        self.assertIn("is a fine-tune", self.refused(weights="someone/Qwen3.5-9B-Uncensored-exl3@" + "a" * 40))

    def test_a_setting_on_a_frozen_launch_is_explained(self):
        said = self.refused(engine=FROZEN, model="qwen3.8-27b", set=["ctx=65536"])
        self.assertIn("is a frozen launch and has no settings to --set", said)

    def test_an_image_that_is_not_admitted_is_refused_before_the_run(self):
        mine = {**lab.profile(ENGINE), "image": "ghcr.io/someone/engine@sha256:" + "a" * 64}
        with patch.object(lab, "profile", return_value=mine):
            self.assertIn("is not an image the registry admits", self.refused())
            with patch.object(lab, "_run_and_record", return_value=(False, {})), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(lab.cmd_try(self.args(image_pending=True)), 1)  # the owner may run now and wait

    def test_admission_is_by_builder_and_needs_a_digest(self):
        digest = "@sha256:" + "a" * 64
        self.assertTrue(image_trust.admitted("ghcr.io/ggml-org/llama.cpp:server-cuda12-b9000" + digest))
        self.assertTrue(image_trust.admitted("vllm/vllm-openai-rocm" + digest))
        self.assertFalse(image_trust.admitted("ghcr.io/ggml-org/llama.cpp:server-cuda12-b9000"))
        self.assertFalse(image_trust.admitted("ghcr.io/someone/llama.cpp" + digest))
        self.assertFalse(image_trust.admitted(None))

    def passing(self, tree):
        proof = {"gates": " ".join(lab.GATES), "tps": 60.0, "prefill": 900, "served": "Qwen3.5-9B-exl3-22ef1303"}
        evidence = {"ok": {gate: True for gate in lab.GATES}}
        with patch.object(lab, "gates", return_value=(True, proof, evidence)), patch.object(lab, "REG", self.reg), \
                patch.object(lab, "model_problem", return_value=None), patch.object(lab.model_files, "hub_tree", tree), \
                contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertEqual(lab.cmd_try(self.args()), 0)
            [recipe] = (self.reg / "recipes").rglob("*.json")
            return recipe, said.getvalue(), lab.submission(recipe)

    def test_a_passing_run_leaves_the_recipe_its_record_and_the_build(self):
        tree = lambda repo, revision: [{"type": "file", "path": "model.safetensors", "size": 6_500_000_000}]
        recipe, said, files = self.passing(tree)
        r = json.loads(recipe.read_text(encoding="utf-8"))
        [record] = (self.root / "lab/runs").glob("*.json")
        self.assertEqual(r["proof"][0]["log"], lab.record_hash(record.read_text(encoding="utf-8")))
        build = json.loads((self.reg / "builds" / f"{WEIGHTS}.json").read_text(encoding="utf-8"))
        self.assertEqual(build, {"format": "EXL3", "size_gb": 6.5})
        self.assertIn("the pull request holds these files and nothing else", said)
        self.assertEqual(files[:2], [recipe.relative_to(self.root).as_posix(), record.relative_to(self.root).as_posix()])
        self.assertTrue(any(f.endswith(f"builds/{WEIGHTS}.json") for f in files))
        self.assertTrue(any("(missing)" in f and "models/qwen3.5-9b.json" in f for f in files))  # the temporary registry has no model

    def test_a_run_without_the_hub_still_writes_the_recipe_and_names_the_command(self):
        def offline(repo, revision):
            raise OSError("no route to the Hub")
        recipe, said, _ = self.passing(offline)
        self.assertTrue(recipe.exists())
        self.assertIn("the build record was not written (no route to the Hub): run python3 lab/lab.py build", said)


if __name__ == "__main__":
    unittest.main()
