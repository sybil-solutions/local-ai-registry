// Load only the index and one card from this Pages deployment. Importing the
// catalog here would bundle the full registry into every Worker invocation.
import { detect } from "../../../../sdk/js/detect.js";

type Env = { ASSETS: { fetch: (input: Request) => Promise<Response> } };

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body, null, 2), { status, headers: {
    "content-type": "application/json", "access-control-allow-origin": "*",
    "cache-control": status === 200 ? "public, max-age=0, must-revalidate" : "no-store",
  } });

export const onRequestGet = async ({ request, env }: { request: Request; env: Env }) => {
  const q = new URL(request.url).searchParams;
  const gpu = q.get("gpu");
  const asset = async (path: string) => {
    const res = await env.ASSETS.fetch(new Request(new URL(`/api/v2/${path}`, request.url)));
    if (!res.ok) throw new Error("Missing asset");
    return res.json();
  };
  try {
    const index = await asset("cards-index.json");
    if (!/^[a-f0-9]{64}$/.test(index.release)) throw new Error("Missing release");
    const id = detect(index, gpu ?? "", Number(q.get("vram")) || undefined);
    if (!id) return json({ error: "no recipe for that GPU", gpu }, 404);
    const card = await asset(`gpus/${id}.json`);
    if (card.release !== index.release || card.id !== id || !Array.isArray(card.recipes)) {
      throw new Error("Inconsistent card");
    }
    const [recipe = null, ...alternatives] = card.recipes;
    return json({ release: card.release, gpu: { id, name: card.name, vram_gb: card.vram_gb }, recipe, alternatives });
  } catch {
    return json({ error: "registry assets unavailable or inconsistent" }, 502);
  }
};
