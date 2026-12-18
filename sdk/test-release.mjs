import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { catalog, RELEASE_URL } from "./js/index.js";

const [url, pythonDefault] = process.argv.slice(2);
assert.equal(RELEASE_URL, pythonDefault);
const bytes = readFileSync("dist/catalog.json");
const expected = JSON.parse(bytes);
assert.deepEqual(await catalog(url), expected);
assert.deepEqual(await catalog(url.replace("release.json", "catalog.json")), expected);

const manifest = JSON.parse(readFileSync("dist/release.json"));
const calls = [];
let now = Date.now();
Date.now = () => now;
globalThis.fetch = async (target) => {
  calls.push(target);
  if (target === RELEASE_URL) return Response.json(manifest);
  assert.equal(target, RELEASE_URL.replace("release.json", `catalog.json?release=${manifest.id}`));
  return new Response(calls.length === 2 ? bytes.subarray(0, -1) : bytes);
};
await assert.rejects(catalog(), /hash mismatch/);
const [a, b] = await Promise.all([catalog(), catalog()]);
assert.equal(a, b);
assert.deepEqual(a, expected);
assert.equal(await catalog(), a);
assert.equal(calls.length, 4);
now += 301000;
assert.deepEqual(await catalog(), expected);
assert.equal(calls.length, 6);
now += 301000;
manifest.files["catalog.json"].bytes++;
await assert.rejects(catalog(), /invalid registry release/);
globalThis.fetch = async () => new Response(new Uint8Array(64_001));
await assert.rejects(catalog(), /size limit/);
