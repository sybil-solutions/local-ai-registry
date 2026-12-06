import datetime as dt
import json
import unittest
from unittest.mock import patch

import catalog
import lab


class NoClock(dt.date):
    @classmethod
    def today(cls):
        raise AssertionError("the catalog build read the clock")


class CatalogOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(catalog.dt, "date", NoClock):
            cls.text = catalog.build()
        cls.cat = json.loads(cls.text)
        cls.recipes = cls.cat["recipes"]
        cls.setups = [(card, s) for card, c in cls.cat["cards"].items() for s in c["setups"]]

    def tps(self, key):
        return self.recipes[key]["proof"][0].get("tps") or 0

    def proof(self, key):
        return catalog.proof_rank(self.recipes[key])

    def needs(self, key):
        return bool(self.recipes[key]["launch"].get("needs"))

    def owner(self, key):
        r = self.recipes[key]
        return catalog.owner_pick(json.loads((lab.REG / "prefer.json").read_text(encoding="utf-8")), r, key.rsplit("/", 1)[1], self.proof(key))

    def test_the_build_reads_no_clock_and_is_the_same_every_time(self):
        self.assertEqual(self.text, catalog.build())

    def test_no_recipe_is_left_out_for_its_age(self):
        source = set()
        for f in lab.RECIPES.rglob("*.json"):
            r = json.loads(f.read_text(encoding="utf-8"))
            if not r["proof"][0].get("withdrawn") and not lab.render(r).get("companion"):
                source.add(f.relative_to(lab.RECIPES).with_suffix("").as_posix())
        self.assertEqual(set(self.recipes), source)
        listed = [k for _, s in self.setups for k in s["picks"] + s["more"]]
        self.assertEqual(sorted(listed), sorted(source), "every recipe is in exactly one setup, once")

    def test_each_model_has_a_default_and_its_recipes_are_best_first(self):
        for card, s in self.setups:
            for m in s["models"]:
                keys, first = m["recipes"], m["default"]
                where = f"{card} {s['label']} {m['model']}"
                self.assertEqual(first, keys[0], where)
                self.assertTrue(all(self.recipes[k]["model"] == m["model"] for k in keys), where)
                if not self.owner(first):
                    # the best proof the model has here, and one any machine with the card can run when there is one
                    self.assertEqual(self.proof(first), min(map(self.proof, keys)), where)
                    same = [k for k in keys if self.proof(k) == self.proof(first)]
                    self.assertEqual(self.needs(first), all(map(self.needs, same)), where)
                    # an unmeasured recipe is never the default over a measured one of the same proof and host need
                    peers = [k for k in same if self.needs(k) == self.needs(first)]
                    self.assertEqual(bool(self.tps(first)), any(map(self.tps, peers)), where)
                timed = [k for k in keys if self.tps(k)]
                if timed:
                    best = [k for k in timed if self.proof(k) == min(map(self.proof, timed))]
                    self.assertEqual(self.tps(m["fastest"]), max(map(self.tps, best)), where)
                else:
                    self.assertIsNone(m["fastest"], where)
                ctx = lambda k: self.recipes[k]["launch"]["ctx"]
                self.assertEqual(ctx(m["longest"]), max(map(ctx, keys)), where)

    def test_the_picks_are_the_defaults_of_the_first_three_models(self):
        for card, s in self.setups:
            self.assertEqual(s["picks"], [m["default"] for m in s["models"][:3]], card)
            self.assertEqual(s["picks"] + s["more"], s["picks"] + [k for m in s["models"] for k in m["recipes"] if k not in s["picks"]], card)
        for card, c in self.cat["cards"].items():
            one = next((s for s in c["setups"] if s["cards"] == s["machines"] == 1), {"picks": [], "more": [], "models": []})
            self.assertEqual((c["picks"], c["more"], c["models"]), (one["picks"], one["more"], one["models"]), card)

    def test_a_tested_recipe_leads_wherever_there_is_one(self):
        for card, s in self.setups:
            every = s["picks"] + s["more"]
            if not self.owner(s["picks"][0]):
                self.assertEqual(self.proof(s["picks"][0]), min(map(self.proof, every)), f"{card} {s['label']}")

    def test_every_owner_decision_names_something_the_catalog_has(self):
        prefer = json.loads((lab.REG / "prefer.json").read_text(encoding="utf-8"))
        for key, decision in prefer.items():
            card, model = key.split("/")
            mine = [k for k, r in self.recipes.items() if r["card"] == card and r["model"] == model]
            if decision.get("recipe"):
                self.assertTrue(any(k.endswith("/" + decision["recipe"]) for k in mine), f"{key}: no recipe {decision['recipe']}")
            else:
                kinds = {lab.profile(self.recipes[k]["engine"]).get("engine") for k in mine}
                self.assertIn(decision["engine"], kinds, f"{key}: no {decision['engine']} recipe for this card and model; delete the decision")


if __name__ == "__main__":
    unittest.main()
