"""Replaying a checked-out revision must not depend on the clock, platform or Git history."""
import datetime as dt
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import catalog
import release


class NoClock(dt.date):
    @classmethod
    def today(cls):
        raise AssertionError("a catalog build used the wall clock")


class ReleaseTest(unittest.TestCase):
    def test_build_uses_only_committed_policy(self):
        with patch.object(catalog.dt, "date", NoClock):
            self.assertEqual(catalog.build().encode(), catalog.OUT.read_bytes())

    def test_age_boundary_is_inclusive_and_changes_only_on_review(self):
        recipe = {"card": "gpu", "model": "m", "proof": [{"tps": 20}], "weights": "w", "engine": "e@digest"}
        hw = dict(name="GPU", vendor="gpu", backend="gpu", vram_gb=12, bandwidth_gb_s=100, match={})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = root / "registry"
            recipes = reg / "recipes"
            recipes.mkdir(parents=True)
            (recipes / "test.json").write_bytes(json.dumps(recipe).encode())
            policy = dict(models={"m": dict(family="f", released="2026-04-22")}, families=["f"], max_age_days=240)
            with (patch.object(catalog, "ROOT", root),
                  patch.multiple(catalog.lab, REG=reg, RECIPES=recipes, render=lambda _: {},
                                 card=lambda _: hw, profile=lambda _: {}, profile_file=lambda _: root / "e.json")):
                for day, expected in [(18, ["test"]), (19, [])]:
                    policy["age_as_of"] = f"2026-12-{day}"
                    (reg / "models.json").write_bytes(json.dumps(policy).encode())
                    self.assertEqual(list(json.loads(catalog.build())["recipes"]), expected)

    def test_release_binds_exact_files_and_policy(self):
        files = release.render()
        manifest = json.loads(files["release.json"])
        self.assertEqual(set(files), {"release.json", *manifest["files"]})
        for name, info in manifest["files"].items():
            self.assertEqual(info["bytes"], len(files[name]))
            self.assertEqual(info["sha256"], release.digest(files[name]))
        policy = manifest["policy"]
        for name in manifest["files"]:
            altered = {**files, name: files[name].replace(b"\n", b"\r\n")}
            self.assertNotEqual(release.describe(altered, policy)["id"], manifest["id"], name)
        self.assertNotEqual(release.describe(files, {**policy, "max_age_days": policy["max_age_days"] + 1})["id"], manifest["id"])
        with self.assertRaisesRegex(ValueError, "body hash"):
            release.describe({**files, "catalog.json": files["catalog.json"].replace(b'catalog/4', b'catalog/5')}, policy)
        with self.assertRaisesRegex(ValueError, "plugin schema"):
            release.describe({**files, "plugin/v3/recipes.json": files["plugin/v2/recipes.json"]}, policy)

    def test_bundle_replays_without_git_or_a_network(self):
        files = release.render()
        first, second = io.BytesIO(), io.BytesIO()
        release.archive(files, first)
        release.archive(dict(reversed(files.items())), second)
        self.assertEqual(first.getvalue(), second.getvalue())
        first.seek(0)
        with tarfile.open(fileobj=first, mode="r:gz") as tar:
            self.assertEqual(tar.getnames(), sorted(files))
            for name, data in files.items():
                self.assertEqual(tar.extractfile(name).read(), data)

    def test_server_zip_is_reproducible_and_contains_only_distribution_files(self):
        files = release.render()
        first, second = io.BytesIO(), io.BytesIO()
        release.server_archive(files, first)
        release.server_archive(dict(reversed(files.items())), second)
        self.assertEqual(first.getvalue(), second.getvalue())
        with zipfile.ZipFile(first) as archive:
            prefix = "local-ai-server/"
            expected = {*release.SERVER_SOURCES, *release.FILES.values(), release.MANIFEST,
                        "server.mjs", "README.md", "package.json"}
            self.assertEqual(archive.namelist(), sorted(prefix + name for name in expected))
            for name, source in {**release.FILES, "release.json": release.MANIFEST}.items():
                self.assertEqual(archive.read(prefix + source), files[name])
            for name in release.SERVER_SOURCES:
                self.assertEqual(archive.read(prefix + name), (release.ROOT / name).read_bytes())
            for entry in archive.infolist():
                self.assertEqual(entry.external_attr >> 16, 0o100644)
                self.assertEqual(entry.date_time, (1980, 1, 1, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
