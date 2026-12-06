// Cloudflare Pages Function: GET /api/v2/pick?gpu=<name the driver reports>&vram=<GB> -> the recommended recipe and the others.
// With &model=<model id> it answers with that model's default recipe on the card instead.
// Reads the static API assets via env.ASSETS instead of bundling the full catalog.json into the Worker script,
// keeping the compiled Worker tiny (<10 KB) well under Cloudflare Pages' bundle limits as the registry grows.
import { detect } from "../../../../sdk/js/index.js";

type Env = { ASSETS: { fetch: (input: Request | string) => Promise<Response> } };

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body, null, 2), { status, headers: { "content-type": "application/json", "access-control-allow-origin": "*", "cache-control": "public, max-age=300" } });

export const onRequestGet = async ({ request, env }: { request: Request; env: Env }) => {
  const q = new URL(request.url).searchParams;
  const idxRes = await env.ASSETS.fetch(new Request(new URL("/api/v2/cards-index.json", request.url)));
  if (!idxRes.ok) return json({ error: "cards index unavailable" }, 502);
  const index = await idxRes.json();
  const id = detect(index, q.get("gpu") ?? "", Number(q.get("vram")) || undefined);
  if (!id) return json({ error: "no recipe for that GPU", gpu: q.get("gpu") }, 404);
  const gpuRes = await env.ASSETS.fetch(new Request(new URL(`/api/v2/gpus/${id}.json`, request.url)));
  if (!gpuRes.ok) return json({ error: "no recipe for that GPU", gpu: q.get("gpu") }, 404);
  const c: { name: string; vram_gb: number; recipes?: unknown[]; defaults?: Record<string, unknown>; setups?: { label: string }[] } = await gpuRes.json();
  const gpu = { id, name: c.name, vram_gb: c.vram_gb };
  const model = q.get("model");
  if (model) {
    const recipe = Object.prototype.hasOwnProperty.call(c.defaults ?? {}, model) ? c.defaults![model] : undefined;
    return recipe ? json({ gpu, model, recipe }) : json({ error: "no recipe for that model on this GPU", gpu, model, models: Object.keys(c.defaults ?? {}) }, 404);
  }
  const [first, ...rest] = c.recipes ?? [];
  // a card that only runs in a group (four in one machine, several machines) has no one-card recipe to hand out
  if (!first) return json({ error: "no one-card recipe for that GPU", gpu, setups: (c.setups ?? []).map((s) => s.label) }, 404);
  return json({ gpu, recipe: first, alternatives: rest });
};
