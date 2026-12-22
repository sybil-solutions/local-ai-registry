import { normalize } from "@/components/RegistryUI";
import type { HardwareDirectoryRow } from "./configurations";
export async function detect(registry: HardwareDirectoryRow[]) {
  function identify(raw: string) {
    const s = normalize(
      raw.replace(/\((?:tm|r)\)/gi, "").replace(/\b(?:geforce|series|graphics|gpu|corporation)\b/gi, ""),
    );
    if (/swiftshader|llvmpipe|softpipe|software|basicrender|lavapipe|virgl/.test(s)) return [];
    const token = s.match(
      /(?:rtx|gtx)(?:pro|a)?\d{4}(?:ti)?(?:super)?(?:ada|blackwell)?|applem[1-9](?:pro|max|ultra)?|rx\d{4}(?:xtx|xt|m)?|arc(?:pro)?(?:[ab]\d{2,3}|\d{3}v)|radeon(?:pro)?(?:w|r)?\d{4}[ms]?|instinctmi\d+x|dgxspark/,
    );
    if (!token) return [];
    const family = token[0];
    return registry.filter((x) => {
      const n = normalize(x.name.replace(/\s*\d+\s*GB\b/gi, ""));
      if (/laptop|mobile/.test(s) && !n.includes("laptop")) return false;
      return (
        n === family ||
        n === family + "laptop" ||
        n === "radeon" + family ||
        n === family + "gb10" ||
        n === family + "blackwell" ||
        n === family + "ada"
      );
    });
  }
  async function adapterName() {
    const gpu = (
      navigator as Navigator & {
        gpu?: {
          requestAdapter: (opts: {
            powerPreference: string;
          }) => Promise<{ info?: { vendor: string; description: string; isFallbackAdapter: boolean } } | null>;
        };
      }
    ).gpu;
    let name = "";
    try {
      const c = document.createElement("canvas"),
        gl = c.getContext("webgl2", { powerPreference: "high-performance" }) || c.getContext("webgl");
      const ext = gl?.getExtension("WEBGL_debug_renderer_info");
      if (gl && ext) name = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || "";
      gl?.getExtension("WEBGL_lose_context")?.loseContext();
    } catch {}
    if (!identify(name).length && gpu) {
      try {
        const a = await gpu.requestAdapter({ powerPreference: "high-performance" });
        const info = a?.info;
        if (info && !info.isFallbackAdapter) {
          const alt = [info.vendor, info.description].filter(Boolean).join(" ");
          if (!name || identify(alt).length) name = alt;
        }
      } catch {}
    }
    return name;
  }
  return identify(await adapterName());
}
