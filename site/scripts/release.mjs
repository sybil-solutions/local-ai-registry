// Both Pages and the standalone server derive their assets from the same
// verified bytes. JSON.stringify would change floats and Unicode escapes.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";

const root = fileURLToPath(new URL("../../", import.meta.url));
const sha256 = (data) => createHash("sha256").update(data).digest("hex");

export function releaseAssets(bundle) {
  function read(name) {
    return readFileSync(bundle ? join(bundle, name) : join(root, name.startsWith("plugin/") ? "" : "dist", name));
  }
  const manifest = read("release.json");
  const { id: release, ...body } = JSON.parse(manifest);
  // The release compiler writes recursively sorted keys and ASCII fields.
  if (body.schema !== "local-ai-registry/release/1" || sha256(JSON.stringify(body)) !== release) {
    throw new Error("Invalid release manifest");
  }
  const assets = new Map([["release.json", manifest]]);
  for (const name of ["catalog.json", "hardware.json", "plugin/v2/recipes.json", "plugin/v3/recipes.json"]) {
    const data = read(name);
    if (body.files[name]?.bytes !== data.length || body.files[name].sha256 !== sha256(data)) {
      throw new Error(`${name} differs from release.json. Rebuild or restore the complete release.`);
    }
    assets.set(name, data);
  }

  const cat = JSON.parse(assets.get("catalog.json"));
  const cards = {};
  for (const [id, { picks, ...card }] of Object.entries(cat.cards)) {
    if (!/^[a-z0-9][a-z0-9-]*$/.test(id)) throw new Error(`Invalid card id ${id}`);
    const { name, vram_gb, match } = card;
    cards[id] = { name, vram_gb, match };
    const recipes = picks.map((key) => {
      const recipe = cat.recipes[key];
      if (recipe?.card !== id) throw new Error(`Invalid pick for ${id}: ${key}`);
      return { key, ...recipe };
    });
    assets.set(`gpus/${id}.json`, JSON.stringify({ release, id, ...card, recipes }, null, 2));
  }
  assets.set("cards-index.json", JSON.stringify({ release, cards }));
  return assets;
}
