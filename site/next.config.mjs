import path from "node:path";
import { fileURLToPath } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
/** A static site: every page, preview image and /api/v2 file is built ahead; /api/v2/pick is a Cloudflare Pages Function. */
export default {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  outputFileTracingRoot: path.join(here, ".."),
};
