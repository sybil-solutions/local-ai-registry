"""A pull request leaves the generated files alone: each is current, or byte for byte the base's, and nothing else."""
import unittest

import generated

BUILT = {"dist/catalog.json": "new catalog\n", "plugin/v3/recipes.json": "new plugin\n"}
BASE = {"dist/catalog.json": b"old catalog\n", "plugin/v3/recipes.json": b"old plugin\n"}


def check(disk, base="abc123"):
    return generated.check(base, built=BUILT, disk=lambda path: disk.get(path), at=lambda commit, path: BASE.get(path))


class GeneratedFilesTests(unittest.TestCase):
    def test_files_left_as_on_main_pass(self):
        self.assertEqual(check(BASE), [])

    def test_files_built_from_the_tree_pass(self):
        self.assertEqual(check({k: v.encode() for k, v in BUILT.items()}), [])

    def test_a_file_that_is_neither_is_refused(self):
        bad = check({**BASE, "dist/catalog.json": b"old catalog\nwith something added\n"})
        self.assertEqual(len(bad), 1)
        self.assertIn("dist/catalog.json is neither current nor as on main", bad[0])

    def test_a_missing_file_is_refused(self):
        self.assertEqual(len(check({"dist/catalog.json": BASE["dist/catalog.json"]})), 1)

    def test_without_a_base_only_current_files_pass(self):
        self.assertEqual(len(check(BASE, base=None)), 2)
        self.assertEqual(check({k: v.encode() for k, v in BUILT.items()}, base=None), [])

    def test_every_generated_file_builds_from_the_registry(self):
        built = generated.fresh()
        self.assertEqual(sorted(built), ["dist/catalog.json", "dist/hardware.json", "plugin/v2/recipes.json", "plugin/v3/recipes.json"])
        self.assertTrue(all(text.endswith("\n") for text in built.values()))


if __name__ == "__main__":
    unittest.main()
