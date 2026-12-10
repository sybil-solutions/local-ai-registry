"""A recipe whose model makes something other than text (`kind`) is kept apart: the catalog files it under `more`,
and nothing a client from before kinds reads as text models (`recipes`, a card's picks, the plugin exports) has it."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import catalog
import export_plugin
import lab

IMAGE = json.loads((lab.RECIPES / "intel/intel-arc-b390-64gb/flux.2-klein-4b.sd.cpp.image.json").read_text(encoding="utf-8"))


class KindTests(unittest.TestCase):
    def check(self, r):
        """`lab.py check` on this one recipe, filed where its path says: its exit code and what it printed."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.multiple(lab, RECIPES=root / "registry/recipes", ROOT=root, RUNS=root / "lab/runs"):
                out = lab.recipe_path(r, lab.render(r))
                out.parent.mkdir(parents=True)
                out.write_text(json.dumps(r, separators=(",", ":")) + "\n", encoding="utf-8")
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    return lab.cmd_check(None), said.getvalue()

    def test_a_recipe_of_another_kind_is_named_for_its_kind_and_passes_without_a_context(self):
        self.assertEqual(lab.recipe_path(IMAGE, lab.render(IMAGE)).name, "flux.2-klein-4b.sd.cpp.image.json")
        self.assertEqual(self.check(IMAGE)[0], 0)

    def test_an_unknown_kind_and_a_kind_the_model_does_not_have_are_refused(self):
        code, said = self.check({**IMAGE, "kind": "video"})
        self.assertEqual(code, 1)
        self.assertIn("kind is one of", said)
        code, said = self.check({k: v for k, v in IMAGE.items() if k != "kind"})  # an image model filed as a text one
        self.assertEqual(code, 1)
        self.assertIn("kind differs from the model's", said)

    def test_the_catalog_keeps_other_kinds_out_of_everything_read_as_text_models(self):
        cat = json.loads(catalog.build())
        key = "intel/intel-arc-b390-64gb/flux.2-klein-4b.sd.cpp.image"
        self.assertEqual(cat["more"][key]["kind"], "image")
        self.assertEqual(cat["more"][key]["card"], "intel-arc-b390-64gb")
        self.assertTrue(all(r.get("kind") in lab.KINDS for r in cat["more"].values()))
        self.assertFalse(any("kind" in r for r in cat["recipes"].values()))
        self.assertFalse(set(cat["more"]) & set(cat["recipes"]))
        named = {k for c in cat["cards"].values() for s in [c, *c["setups"]] for k in s["picks"] + s["more"]}
        self.assertFalse(named & set(cat["more"]))
        self.assertEqual(named, set(cat["recipes"]))  # every recipe a card names is there, as before
        models = {r["model"] for r in cat["more"].values()}
        self.assertFalse(models & {r["model"] for r in cat["recipes"].values()})
        for version in (2, 3):
            exported = json.loads(export_plugin.build(version))
            names = {cat["models"][m]["name"] for m in models}
            self.assertFalse([e["id"] for h in exported["hardware"].values() for e in h["recipes"] if e["name"] in names])


if __name__ == "__main__":
    unittest.main()
