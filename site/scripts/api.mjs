// Materialize only after the full release has passed validation.
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { releaseAssets } from "./release.mjs";

const assets = releaseAssets();
const out = new URL("../public/api/v2/", import.meta.url);
rmSync(out, { recursive: true, force: true });
for (const [name, data] of assets) {
  const path = new URL(name, out);
  mkdirSync(new URL(".", path), { recursive: true });
  writeFileSync(path, data);
}
console.log(`api: ${assets.size} files for release ${JSON.parse(assets.get("release.json")).id}`);
