"""The pin report names the files behind a pin that is gone, and separates a moved repo from a lost one."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pin_health


WEIGHTS = "TheMelonGod/Qwen3.5-9B-exl3@22ef1303062e0f6d0b282440f8c1f685947f4938"
IMAGE = "ghcr.io/0xsero/vllm-openai@sha256:" + "a" * 64


def registry(root):
    """A tiny registry: one recipe, one launch and models.json, each naming a pin."""
    (root / "registry/recipes/nvidia/rtx-4090-24gb").mkdir(parents=True)
    (root / "registry/launches").mkdir(parents=True)
    (root / "registry/recipes/nvidia/rtx-4090-24gb/mine.exllamav3.128k.json").write_text(json.dumps(
        {"model": "mine", "weights": WEIGHTS, "engine": "exl3@x", "set": {}, "card": "rtx-4090-24gb", "proof": []}), encoding="utf-8")
    (root / "registry/launches/launch.json").write_text(json.dumps(
        {"id": "launch", "image": IMAGE, "args": [], "weights": [{"repo": "other/draft", "revision": "b" * 40, "at": "/models", "layout": "dir"}]}),
        encoding="utf-8")
    (root / "registry/models.json").write_text(json.dumps({"models": {}, "builds": {"third/build@" + "c" * 40: {"size_gb": 1.5}}}), encoding="utf-8")


class PinHealthTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        registry(self.root)

    def run_main(self, answers=None):
        argv = ["--root", str(self.root)]
        if answers is not None:
            f = self.root / "answers.json"
            f.write_text(json.dumps(answers), encoding="utf-8")
            argv += ["--answers", str(f)]
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            return pin_health.main(argv), printed.getvalue()

    def test_every_pin_is_found_with_the_files_that_use_it(self):
        weights, images = pin_health.collect(self.root)
        self.assertEqual(set(weights), {WEIGHTS, "other/draft@" + "b" * 40, "third/build@" + "c" * 40})
        self.assertEqual(images, {"0xsero/vllm-openai@sha256:" + "a" * 64: {"registry/launches/launch.json"}})
        self.assertEqual(weights[WEIGHTS], {"registry/recipes/nvidia/rtx-4090-24gb/mine.exllamav3.128k.json"})

    def test_a_lost_revision_is_reported_with_its_recipe_and_fails(self):
        answers = {"weights": {WEIGHTS: {"status": 404}, "other/draft@" + "b" * 40: {"status": 200},
                               "third/build@" + "c" * 40: {"status": 200}},
                   "images": {"0xsero/vllm-openai@sha256:" + "a" * 64: {"status": 200}}}
        code, out = self.run_main(answers)
        self.assertEqual(code, 1)
        self.assertIn(WEIGHTS, out)
        self.assertIn("mine.exllamav3.128k.json", out)
        self.assertIn("3/4 resolve, 1 gone, 0 moved", out)

    def test_a_moved_repo_is_listed_apart_and_does_not_fail(self):
        answers = {"weights": {WEIGHTS: {"status": 307, "location": "/api/models/New/Name/revision/x"},
                               "other/draft@" + "b" * 40: {"status": 200}, "third/build@" + "c" * 40: {"status": 200}},
                   "images": {"0xsero/vllm-openai@sha256:" + "a" * 64: {"status": 200}}}
        code, out = self.run_main(answers)
        self.assertEqual(code, 0)
        self.assertIn("Moved", out)
        self.assertIn("/api/models/New/Name/revision/x", out)

    def test_all_resolving_pins_are_quiet(self):
        answers = {"weights": {p: {"status": 200} for p in (WEIGHTS, "other/draft@" + "b" * 40, "third/build@" + "c" * 40)},
                   "images": {"0xsero/vllm-openai@sha256:" + "a" * 64: {"status": 200}}}
        code, out = self.run_main(answers)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "### Pins: 4/4 resolve, 0 gone, 0 moved")

    def test_an_unanswered_pin_counts_as_unreadable(self):
        code, out = self.run_main({})
        self.assertEqual(code, 1)
        self.assertIn("HTTP 0", out)

    def test_the_pin_is_split_before_ghcr_is_asked(self):
        seen = []
        with patch.object(pin_health, "ghcr", side_effect=lambda name, digest: seen.append((name, digest)) or (200, None)):
            pin_health.probe("0xsero/vllm-openai@sha256:" + "a" * 64, "images")
        self.assertEqual(seen, [("0xsero/vllm-openai", "a" * 64)])


if __name__ == "__main__":
    unittest.main()
