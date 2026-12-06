#!/usr/bin/env python3
"""Build dist/catalog.json from the production recipes: every card, its setups (one card, four cards in one machine,
two machines, ...), each with its models best first (`models`: the default recipe for each, the fastest, the one with
the longest context, and every recipe for it best first), its picks (at most 3, one per model, the first recommended)
and the rest of its recipes (more), and each recipe with its rendered launch. The card's own `picks`, `more` and
`models` are its one-card setup, so a client that runs one card never sees a recipe that needs several. `--check`
fails if it is stale.

Nothing is left out for its age: every recipe that is not withdrawn is in the catalog. The order is the two rules
below (DEFAULT and MODELS), and the build reads no clock, so one repository always builds one catalog. Standard library only."""
import datetime as dt, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab

ROOT = lab.ROOT
OUT = ROOT / "dist" / "catalog.json"


def label(hw, n, machines):
    """How people say a setup: "RTX PRO 6000 Blackwell", "4 × RTX PRO 6000 Blackwell (one machine)", "2 × DGX Spark GB10"."""
    name = hw["name"]
    if machines > 1:
        return f"{machines} × {name}" + (f" ({n} cards each)" if n > 1 else "")
    return f"{n} × {name} (one machine)" if n > 1 else name


def owner_pick(prefer, recipe, stem, old):
    """True for the recipe an owner decision names for its card and model, once it is lab-proven (old == 0): a
    reported or legacy recipe is never put first by a decision alone."""
    return old == 0 and (prefer.get(f"{recipe['card']}/{recipe['model']}") or {}).get("recipe") == stem


# The order of a setup, by two rules.
#
# DEFAULT: the recipes of one model, best first; the first is the model's default on that setup.
#  1. an owner decision that names the recipe (registry/prefer.json `recipe`), once it is lab-proven
#  2. proof: passed the six gates (on the card or its sibling), then the older acceptance, then reported by a publisher
#  3. runs on any machine with the card, before one that also needs host RAM, disk or NVMe (`needs`)
#  4. a measured decode speed before none
#  5. the winner of a head-to-head on the card (prefer.json `engine`, lab/compare.py) before the loser
#  6. a context of at least MIN_CTX tokens, room for an agent's instructions, tools and files, before a smaller one
#  7. decode speed, fastest first
#
# MODELS: the models of a setup, best first, each placed by its best recipe; the first three give the picks.
#  1. an owner decision, 2. proof, as above
#  3. GGUF only where nothing else runs: a model with another format here before one with GGUF alone
#  4. runs on any machine with the card
#  5. a current model before one of an older generation (released more than max_age_days before the newest model
#     in registry/models.json); nothing is left out for its age
#  6. family order in registry/models.json, then the newest model, then the default's decode speed
MIN_CTX = 64000


def proof_rank(r):
    """0 for the six gates, 1 for the older acceptance (legacy), 2 for a launch its publisher reported."""
    p = r["proof"][0]
    return 2 if p.get("reported") else 1 if p.get("legacy") else 0


def build():
    meta = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    fam = {f: i for i, f in enumerate(meta["families"])}
    released = {k: dt.date.fromisoformat(m["released"]) for k, m in meta["models"].items() if m.get("released")}
    newest = max(released.values())  # the registry's own clock: no build depends on the day it runs
    prefer = json.loads((lab.REG / "prefer.json").read_text(encoding="utf-8")) if (lab.REG / "prefer.json").exists() else {}
    cards, recipes = {}, {}
    for f in sorted(lab.RECIPES.rglob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["proof"][0].get("withdrawn"):
            continue  # retain historical proofs in source, but do not offer a withdrawn launch
        key = f.relative_to(lab.RECIPES).with_suffix("").as_posix()
        launch = lab.render(r)
        if launch.get("companion"):
            continue  # a second container on a card of another kind: a registry candidate, never a one-card recipe
        recipes[key] = {**r, "launch": launch, "profile": lab.profile_file(r["engine"].split("@")[0] + ".json").relative_to(ROOT).as_posix()}
        m, old = meta["models"].get(r["model"]), proof_rank(r)
        day = released.get(r["model"])
        aged = not day or (newest - day).days > meta["max_age_days"]
        mf = (fam.get(m["family"], len(fam)) if m else len(fam), -day.toordinal() if day else 0)
        gguf = r["engine"].startswith("llama") or "gguf" in r["weights"].lower()
        # an engine swap needs a head-to-head on the card (lab/compare.py): until then a lab-template SGLang-EXL3 recipe
        # stays below the ExLlamaV3 one for the same model, and after a win the loser goes below
        won = (prefer.get(f"{r['card']}/{r['model']}") or {}).get("engine")
        kind = lab.profile(r["engine"]).get("engine")
        demoted = (won and kind != won and kind in ("sglang", "tabbyapi", "exllamav3")) or (not won and r["engine"].startswith("sglang-exl3@"))
        owner, needs = not owner_pick(prefer, r, f.stem, old), bool(launch.get("needs"))
        setup = (launch.get("cards") or 1, launch.get("machines") or 1)
        cards.setdefault(r["card"], {}).setdefault(setup, []).append({
            "key": key, "model": r["model"], "ctx": launch.get("ctx") or 0, "tps": r["proof"][0].get("tps") or 0, "old": old, "needs": needs,
            "default": (owner, old, needs, not r["proof"][0].get("tps"), bool(demoted)), "place": (owner, old, gguf, needs, aged, *mf)})
    out_cards = {}
    for card, by_setup in sorted(cards.items()):
        hw = lab.card(card)
        setups = []
        for (n, machines), rows in sorted(by_setup.items(), key=lambda s: (s[0][0] * s[0][1], s[0][1])):  # smallest first
            by_model = {}
            for x in rows:
                by_model.setdefault(x["model"], []).append(x)
            models = []
            for model, xs in by_model.items():
                xs.sort(key=lambda x: (*x["default"], x["ctx"] < MIN_CTX, -x["tps"], x["key"]))
                timed = [x for x in xs if x["tps"]]
                best_proof = min((x["old"] for x in timed), default=None)  # a lab measurement over a claimed one
                fastest = max((x for x in timed if x["old"] == best_proof), key=lambda x: x["tps"], default=None)
                models.append((min(x["place"] for x in xs), -xs[0]["tps"], model,
                               {"model": model, "default": xs[0]["key"], "fastest": fastest and fastest["key"],
                                "longest": max(xs, key=lambda x: x["ctx"])["key"], "recipes": [x["key"] for x in xs]}))
            models = [m[-1] for m in sorted(models, key=lambda m: m[:3])]
            picks = [m["default"] for m in models[:3]]
            more = [k for m in models for k in m["recipes"] if k not in picks]  # every other recipe, model by model
            setups.append({"cards": n, "machines": machines, "label": label(hw, n, machines), "vram_gb": hw["vram_gb"] * n * machines,
                           "picks": picks, "more": more, "models": models})
        one = next((s for s in setups if s["cards"] == s["machines"] == 1), {"picks": [], "more": [], "models": []})
        out_cards[card] = {**{k: hw[k] for k in ("name", "vendor", "backend", "vram_gb", "bandwidth_gb_s", "match")},
                           "picks": one["picks"], "more": one["more"], "models": one["models"], "setups": setups}
    body = {"schema": "local-ai-registry/catalog/4", "models": meta["models"], "builds": meta.get("builds", {}), "cards": out_cards,
            "recipes": dict(sorted(recipes.items()))}
    text = json.dumps(body, separators=(",", ":"), sort_keys=True)
    return json.dumps({**body, "sha256": hashlib.sha256(text.encode()).hexdigest()}, separators=(",", ":"), sort_keys=True) + "\n"


if __name__ == "__main__":
    text = build()
    if "--check" in sys.argv:
        ok = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("dist/catalog.json is current" if ok else "dist/catalog.json is stale: run lab/catalog.py")
        sys.exit(0 if ok else 1)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(text)} bytes")
