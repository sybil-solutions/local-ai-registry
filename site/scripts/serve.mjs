// A read-only release server for an offline clone or an extracted bundle.
// Only the in-memory manifest, downloads and per-card assets are addressable.
import { createServer } from "node:http";
import { parseArgs } from "node:util";
import { onRequestGet } from "../functions/api/v2/pick.ts";
import { releaseAssets } from "./release.mjs";

const { values } = parseArgs({ options: {
  bundle: { type: "string" },
  host: { type: "string", default: "127.0.0.1" },
  port: { type: "string", default: "8787" },
} });
const assets = releaseAssets(values.bundle);
const headers = { "content-type": "application/json", "access-control-allow-origin": "*", "cache-control": "no-cache" };
const asset = ({ url }) => {
  const path = new URL(url).pathname;
  const data = path.startsWith("/api/v2/") && assets.get(path.slice("/api/v2/".length));
  return data ? new Response(data, { headers }) : Response.json({ error: "unknown asset" }, { status: 404, headers });
};
const server = createServer(async (req, res) => {
  if (!["GET", "HEAD"].includes(req.method)) {
    res.writeHead(405, { Allow: "GET, HEAD" }).end();
    return;
  }
  try {
    const request = new Request("http://localhost" + req.url);
    const response = new URL(request.url).pathname === "/api/v2/pick"
      ? await onRequestGet({ request, env: { ASSETS: { fetch: asset } } })
      : asset(request);
    const data = req.method === "HEAD" ? undefined : new Uint8Array(await response.arrayBuffer());
    res.writeHead(response.status, Object.fromEntries(response.headers)).end(data);
  } catch {
    res.writeHead(400).end();
  }
});
server.listen(Number(values.port), values.host, () => {
  const { address, port } = server.address();
  console.log(`http://${address.includes(":") ? "[" + address + "]" : address}:${port}/api/v2/release.json`);
});
