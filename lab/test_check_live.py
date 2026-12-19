import json
import unittest
from unittest.mock import patch

import check_live
import digest
import release


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.site = "https://example.invalid"
        self.api = self.site + "/api/v2"
        self.raw = "https://raw.invalid"
        cards = {"one": {"name": "One", "vram_gb": 12, "match": {}, "picks": ["best", "next"]},
                 "multi": {"name": "Multi", "vram_gb": 24, "match": {}, "picks": []}}
        cat = {"cards": cards, "recipes": {"best": {"card": "one"}, "next": {"card": "one"}}}
        rid = "a" * 64
        self.files = {"catalog.json": json.dumps(cat).encode(), "release.json": json.dumps({"id": rid}).encode(),
                      "hardware.json": b"{}", "plugin/v2/recipes.json": b"2", "plugin/v3/recipes.json": b"3"}
        self.urls = {f"{self.api}/{name}": data for name, data in self.files.items()}
        for name, path in {**release.FILES, "release.json": release.MANIFEST}.items():
            self.urls[f"{self.raw}/{path}"] = self.files[name]
        self.urls[self.site + "/hardware/"] = rid.encode()
        index = {"release": rid, "cards": {}}
        for key, row in cards.items():
            name, vram = row["name"], row["vram_gb"]
            specs = {"name": name, "vram_gb": vram}
            index["cards"][key] = {**specs, "match": {}}
            recipes = [{"key": k, "card": key} for k in row["picks"]]
            self.urls[f"{self.api}/gpus/{key}.json"] = json.dumps({
                "release": rid, "id": key, **specs, "match": {}, "recipes": recipes}).encode()
            self.urls[f"{self.api}/pick?gpu={name}&vram={vram}"] = json.dumps({
                "release": rid, "gpu": {"id": key, **specs},
                "recipe": recipes[0] if recipes else None, "alternatives": recipes[1:]}).encode()
        self.urls[f"{self.api}/cards-index.json"] = json.dumps(index).encode()

    def test_checks_every_surface_including_raw_mirrors(self):
        check_live.check(self.files, self.site, self.raw, self.urls.__getitem__)
        for url in self.urls:
            changed = {**self.urls, url: b"null"}
            with self.subTest(url=url), self.assertRaises(check_live.Drift):
                check_live.check(self.files, self.site, self.raw, changed.__getitem__)

    def test_identical_json_with_changed_bytes_and_a_different_pick_fail(self):
        self.urls[self.api + "/catalog.json"] += b"\n"
        with self.assertRaisesRegex(check_live.Drift, "expected SHA-256"):
            check_live.check_api(self.api, self.files, self.urls.__getitem__)
        self.urls[self.api + "/catalog.json"] = self.files["catalog.json"]
        url = self.api + "/pick?gpu=One&vram=12"
        row = json.loads(self.urls[url])
        row["recipe"] = row["alternatives"][0]
        self.urls[url] = json.dumps(row).encode()
        with self.assertRaisesRegex(check_live.Drift, "picks differ"):
            check_live.check_api(self.api, self.files, self.urls.__getitem__)
        self.urls[url] = b"<html>"
        with self.assertRaisesRegex(check_live.Drift, "invalid JSON"):
            check_live.check_api(self.api, self.files, self.urls.__getitem__)

    def test_full_check_catches_drift_outside_the_sample(self):
        with patch.object(check_live, "SAMPLES", ("multi",)):
            for path in ("/gpus/one.json", "/pick?gpu=One&vram=12"):
                changed = {**self.urls, self.api + path: b"null"}
                with self.subTest(path=path):
                    self.assertEqual(check_live.check_api(self.api, self.files, changed.__getitem__), ["multi"])
                    with self.assertRaisesRegex(check_live.Drift, "differ"):
                        check_live.check(self.files, self.site, self.raw, changed.__getitem__, all_cards=True)

    def test_weekly_report_flags_deployment_drift(self):
        with (patch.object(digest, "fetch", return_value=(200, None)), patch.object(digest, "flags", []),
              patch.object(release, "render", return_value=self.files),
              patch.object(check_live, "check_api", side_effect=check_live.Drift("wrong pick"))):
            self.assertIn("wrong pick", digest.site()[-1])
            self.assertIn("registry deployment drift", digest.flags)
