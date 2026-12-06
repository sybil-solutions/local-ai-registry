"""Models and builds are one file each: read back as one object, checked, and written from the Hub by the lab."""
import json
import tempfile
import unittest
from pathlib import Path

import models

REV = "a" * 40
MODEL = {"family": "qwen", "name": "Qwen 9", "released": "2026-10-01", "reasoning": True, "vision": False, "about": "A model."}
TREE = [{"type": "file", "path": "Model-UD-Q4_K_XL.gguf", "size": 17_000_000_000}, {"type": "file", "path": "Model-Q2_K.gguf", "size": 9_000_000_000},
        {"type": "file", "path": "mmproj-F16.gguf", "size": 500_000_000}, {"type": "file", "path": "README.md", "size": 1000}]


class ModelFilesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.reg = Path(self.temp.name) / "registry"
        models.write(self.reg / "families.json", {"families": ["qwen"], "max_age_days": 240})

    def test_the_registry_reads_back_as_one_object(self):
        models.write(models.model_path("qwen-9", self.reg), MODEL)
        models.write(models.build_path(f"org/Repo-GGUF@{REV}", self.reg), {"format": "GGUF · Q4_K_M", "size_gb": 5.1})
        self.assertEqual(models.load(self.reg), {"families": ["qwen"], "max_age_days": 240, "models": {"qwen-9": MODEL},
                                                 "builds": {f"org/Repo-GGUF@{REV}": {"format": "GGUF · Q4_K_M", "size_gb": 5.1}}})
        self.assertEqual(models.problems(self.reg), [])

    def test_the_real_registry_is_well_formed(self):
        self.assertEqual(models.problems(), [])
        self.assertGreater(len(models.load()["models"]), 50)

    def test_a_bad_model_or_build_is_named(self):
        models.write(models.model_path("qwen-9", self.reg), {**MODEL, "family": "nobody", "released": "soon"})
        models.write(models.model_path("Qwen_9", self.reg), MODEL)
        models.write(models.model_path("qwen-8", self.reg), {"name": "Qwen 8"})
        models.write(models.build_path("org/Repo@main", self.reg), {"format": "GGUF", "size_gb": 1})
        models.write(models.build_path(f"org/Repo@{REV}", self.reg), {"format": "GGUF", "size_gb": "big"})
        bad = "\n".join(models.problems(self.reg))
        for said in ("Qwen_9.json: the file name is", "qwen-8.json: needs about, family", "qwen-9.json: family 'nobody'",
                     "Repo@main.json: the path is", f"Repo@{REV}.json: size_gb"):
            self.assertIn(said, bad)

    def test_an_old_models_json_is_refused_and_moved_by_one_command(self):
        models.write(models.model_path("qwen-9", self.reg), MODEL)
        (self.reg / "models.json").write_text(json.dumps({
            "families": ["qwen", "gemma"], "max_age_days": 240,
            "models": {"qwen-9": {**MODEL, "name": "stale copy"}, "gemma-5": {**MODEL, "family": "gemma"}},
            "builds": {f"org/Repo@{REV}": {"format": "EXL3 · 4 bpw", "size_gb": 7}}}), encoding="utf-8")
        self.assertIn("python3 lab/models.py", models.problems(self.reg)[0])
        models.migrate(self.reg)
        meta = models.load(self.reg)
        self.assertFalse((self.reg / "models.json").exists())
        self.assertEqual(meta["families"], ["qwen", "gemma"])
        self.assertEqual(meta["models"]["qwen-9"], MODEL)  # main's file wins over the branch's old copy
        self.assertEqual(meta["models"]["gemma-5"]["family"], "gemma")
        self.assertEqual(meta["builds"][f"org/Repo@{REV}"], {"format": "EXL3 · 4 bpw", "size_gb": 7})
        self.assertEqual(models.problems(self.reg), [])


class BuildFromHubTests(unittest.TestCase):
    def test_the_size_is_what_the_launch_downloads(self):
        tree = lambda repo, revision: TREE
        one = models.build_from_hub(f"org/Model-GGUF@{REV}", ["Model-UD-Q4_K_XL.gguf", "mmproj-F16.gguf"], tree=tree)
        self.assertEqual(one, {"format": "GGUF · UD-Q4_K_XL", "size_gb": 17.5})
        line = models.build_from_hub(f"org/Model-GGUF@{REV}", "Model-Q2_K.gguf,mmproj-F16.gguf", tree=tree)
        self.assertEqual(line, {"format": "GGUF · Q2_K", "size_gb": 9.5})
        whole = models.build_from_hub(f"org/Model-exl3@{REV}", None, hint="tabbyapi-model-exl3-4.0bpw-128k", tree=tree)
        self.assertEqual(whole, {"format": "EXL3 · 4.0 bpw", "size_gb": 26.5})
        self.assertEqual(models.build_from_hub(f"org/Model@{REV}", None, fmt="NVFP4 · mixed", tree=tree)["format"], "NVFP4 · mixed")

    def test_a_file_the_revision_does_not_have_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "has no file Model-Q8_0.gguf"):
            models.build_from_hub(f"org/Model-GGUF@{REV}", ["Model-Q8_0.gguf"], tree=lambda repo, revision: TREE)

    def test_the_format_is_read_from_the_names(self):
        for text, files, want in [("unsloth/Qwen-GGUF", ["UD-IQ4_XS/Qwen-UD-IQ4_XS-00001-of-00002.gguf"], "GGUF · UD-IQ4_XS"),
                                  ("org/Qwen-GGUF llama.cpp-qwen", [], "GGUF"),
                                  ("org/Low", ["Low.gguf", "Qwen-DFlash2-Q4_K_M.gguf"], "GGUF"),
                                  ("mlx-community/Qwen-MLX-4bit", [], "MLX · 4-bit"), ("org/Qwen-NVFP4", [], "NVFP4"),
                                  ("cyankiwi/gemma-AWQ-8bit", [], "AWQ"), ("org/Qwen exllamav3-qwen-exl3-3.05bpw", [], "EXL3 · 3.05 bpw"),
                                  ("Qwen/Qwen4", [], "safetensors")]:
            self.assertEqual(models.guess_format(text, files), want, text)

    def test_a_pin_several_recipes_share_names_each_quant_and_the_largest_size(self):
        first = {"format": "GGUF · Q2_K", "size_gb": 9.5}
        both = models.merge_build(first, {"format": "GGUF · UD-Q4_K_XL", "size_gb": 17.5})
        self.assertEqual(both, {"format": "GGUF · Q2_K, UD-Q4_K_XL", "size_gb": 17.5})
        self.assertEqual(models.merge_build(both, {"format": "GGUF · Q2_K", "size_gb": 9.5}), both)
        self.assertEqual(models.merge_build(None, first), first)
        kept = models.merge_build({"format": "EXL3 · 4 bpw, 6-bit head", "size_gb": 7}, {"format": "EXL3", "size_gb": 7})
        self.assertEqual(kept, {"format": "EXL3 · 4 bpw, 6-bit head", "size_gb": 7})  # a hand-written line is kept


if __name__ == "__main__":
    unittest.main()
