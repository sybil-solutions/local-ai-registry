// Writes the static API into public/api/v2: the catalog, a tiny card index for the Pages Function, and one file per GPU
// with its picks rendered (`recipes`) and each model's default recipe on one card rendered (`defaults`, by model id).
import { readFileSync, writeFileSync, mkdirSync, rmSync } from "node:fs";
const cat = JSON.parse(readFileSync(new URL("../../dist/catalog.json", import.meta.url)));
const out = new URL("../public/api/v2/", import.meta.url);
rmSync(out, { recursive: true, force: true });
mkdirSync(new URL("gpus/", out), { recursive: true });
writeFileSync(new URL("catalog.json", out), JSON.stringify(cat));
const cardsIndex = {
  cards: Object.fromEntries(
    Object.entries(cat.cards).map(([id, c]) => [id, { name: c.name, vram_gb: c.vram_gb, ...(c.match ? { match: c.match } : {}) }]),
  ),
};
writeFileSync(new URL("cards-index.json", out), JSON.stringify(cardsIndex));
for (const [id, c] of Object.entries(cat.cards)) {
  const { picks, ...card } = c;
  const rendered = (k) => ({ key: k, ...cat.recipes[k] });
  writeFileSync(new URL(`gpus/${id}.json`, out), JSON.stringify({ id, ...card, recipes: picks.map(rendered),
    defaults: Object.fromEntries((c.models ?? []).map((m) => [m.model, rendered(m.default)])) }, null, 2));
}
console.log(`api: catalog + cards-index + ${Object.keys(cat.cards).length} gpus`);
