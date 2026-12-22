// Exercise the actual exported bytes and Pages handler, with no network or GPU.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { pick } from "../../sdk/js/index.js";
import { onRequestGet } from "../functions/api/v2/pick.ts";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const file = (path) => read(`../out/api/v2/${path}`);
const release = JSON.parse(read("../../dist/release.json"));
const cat = JSON.parse(read("../../dist/catalog.json"));
for (const name of ["release.json", ...Object.keys(release.files)]) {
  const source = read("../../" + (name.startsWith("plugin/") ? name : "dist/" + name));
  assert(file(name).equals(source), `exported ${name} differs from source`);
}
const index = JSON.parse(file("cards-index.json"));
assert.equal(index.release, release.id);
assert.deepEqual(Object.keys(index.cards), Object.keys(cat.cards));
assert.deepEqual(readdirSync(new URL("../out/api/v2/gpus/", import.meta.url)).sort(),
  Object.keys(cat.cards).map((id) => id + ".json").sort());

function request(gpu, vram, override = {}) {
  const url = new URL("https://registry.invalid/api/v2/pick");
  url.search = new URLSearchParams({ gpu, vram });
  const ASSETS = { fetch: async (req) => {
    const path = new URL(req.url).pathname.replace(/^\/api\/v2\//, "");
    return override[path] ?? new Response(file(path));
  } };
  return onRequestGet({ request: new Request(url), env: { ASSETS } });
}

// Check the initial command on both the hardware and model pages, including
// rows with multiple variants or different RAM/disk requirements.
const pages = new Map();
const links = new Map();
const library = read("../out/models/index.html").toString();
const directory = read("../out/hardware/all/index.html").toString();
for (const [key, { card, model }] of Object.entries(cat.recipes)) {
  const href = `/gpu/${card}/${key.split("/").pop()}/`;
  const detail = read(`../out${href}index.html`).toString();
  assert(detail.includes("LOCAL_AI_RECIPE"), `missing launch script at ${href}`);
  for (const [path, index] of [[`gpu/${card}`, directory], [`models/${model}`, library]]) {
    assert(index.includes(`href="/${path}/"`), `unreachable ${path}`);
    if (!links.has(path)) links.set(path, new Set());
    links.get(path).add(href);
  }
}
for (const [, id] of directory.matchAll(/data-hardware="([^"]+)"/g)) {
  if (cat.cards[id]) continue;
  const page = read(`../out/gpu/${id}/index.html`).toString();
  assert(page.includes("issues/new?template=card.yml"), `missing support link for ${id}`);
}

for (const [id, card] of Object.entries(cat.cards)) {
  const { name, vram_gb, match, picks, ...details } = card;
  assert.deepEqual(index.cards[id], { name, vram_gb, match }, id);
  const recipes = await pick({ gpu: name, vram: vram_gb, all: true }, cat);
  assert.deepEqual(recipes.map(r => r.key), picks, id);
  assert.deepEqual(JSON.parse(file(`gpus/${id}.json`)), {
    release: release.id, id, name, vram_gb, match, ...details, recipes,
  }, id);
  const res = await request(name, vram_gb);
  assert.equal(res.status, 200, id);
  assert.deepEqual(await res.json(), {
    release: release.id, gpu: { id, name, vram_gb }, recipe: recipes[0] ?? null, alternatives: recipes.slice(1),
  }, id);
  for (const setup of card.setups) {
    const groups = new Map();
    for (const key of [...setup.picks, ...setup.more]) {
      const { model, launch, sweep } = cat.recipes[key];
      if (sweep) {
        const page = read(`../out/gpu/${id}/${key.split("/").pop()}/index.html`).toString();
        assert(page.includes(`data-sweep="${sweep.sha256}"`), key);
        assert.deepEqual([...page.matchAll(/data-concurrency="(\d+)"/g)].map(([, c]) => +c),
          sweep.levels.map(row => row.concurrency), key);
        assert(page.includes(`/registry/evidence/${sweep.sha256}.sweep.json`), key);
      }
      const n = launch.needs;
      const group = [model, n?.host_ram_gb, n?.disk_gb, n?.fast_storage, n?.cpus].join("/");
      if (!groups.has(group)) groups.set(group, []);
      groups.get(group).push(key);
    }
    for (const keys of groups.values()) {
      for (const path of [`gpu/${id}`, `models/${cat.recipes[keys[0]].model}`]) {
        if (!pages.has(path)) pages.set(path, new Map());
        pages.get(path).set(keys[0], keys.length);
      }
    }
  }
}
for (const [path, expected] of pages) {
  const page = read(`../out/${path}/index.html`).toString();
  assert(page.includes(release.id), `${path} missing release ID`);
  for (const href of links.get(path)) assert(page.includes(`href="${href}"`), `${path} missing ${href}`);
  const rows = [...page.matchAll(/data-recipe="([^"]+)" data-variant-count="(\d+)"/g)];
  assert.equal(rows.length, expected.size, path);
  assert.deepEqual(new Map(rows.map(([, key, count]) => [key, +count])), expected, path);
}

assert.equal((await request("unknown", 1)).status, 404);
const [id, card] = Object.entries(cat.cards)[0];
const path = `gpus/${id}.json`;
for (const override of [
  { "cards-index.json": new Response("not JSON") },
  { [path]: new Response(null, { status: 404 }) },
  { [path]: Response.json({ ...JSON.parse(file(path)), release: "another release" }) },
  { [path]: Response.json({ ...JSON.parse(file(path)), id: "another card" }) },
]) {
  const res = await request(card.name, card.vram_gb, override);
  assert.equal(res.status, 502);
  assert.equal(res.headers.get("cache-control"), "no-store");
}
console.log(`export ok: ${Object.keys(cat.cards).length} cards, ${pages.size} hardware/model pages, static API and /pick`);
