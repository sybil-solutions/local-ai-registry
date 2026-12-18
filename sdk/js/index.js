// Local AI registry, JavaScript. No dependencies; works in Node 18+, Deno, Bun and browsers.
//   const r = await pick({ gpu: "NVIDIA GeForce RTX 4090", vram: 24 });
//   console.log(command(r));
import { detect } from "./detect.js";
export { detect };

// The direct endpoint stays available to callers with a custom catalog URL.
// By default the SDKs and desktop app track the same release on main.
export const URL = "https://local.sybilsolutions.ai/api/v2/catalog.json";
export const RELEASE_URL = "https://raw.githubusercontent.com/sybil-solutions/local-ai-registry/main/dist/release.json";

async function sha256(data) {
  // Node 18 has Web Crypto in the built-in module but not always on globalThis.
  const subtle = globalThis.crypto?.subtle ?? (await import(/* webpackIgnore: true */ "node:crypto")).webcrypto.subtle;
  return Array.from(new Uint8Array(await subtle.digest("SHA-256", data)), (n) => n.toString(16).padStart(2, "0")).join("");
}

const MAX_CATALOG = 64_000_000;
async function get(url, limit) {
  const response = await fetch(url, { signal: AbortSignal.timeout(30000) });
  if (!response.ok) throw new Error(`catalog: ${response.status}`);
  const reader = response.body?.getReader();
  if (!reader) throw new Error("empty registry response");
  const chunks = [];
  let length = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    length += value.byteLength;
    if (length > limit) {
      await reader.cancel();
      throw new Error("registry response exceeds size limit");
    }
    chunks.push(value);
  }
  const data = new Uint8Array(length);
  let at = 0;
  for (const chunk of chunks) { data.set(chunk, at); at += chunk.byteLength; }
  return data;
}

// The manifest contains only ASCII text and integers. Key order is independent
// of any formatting applied to JSON by a mirror.
const sorted = (_, value) => (value && typeof value === "object" && !Array.isArray(value)
  ? Object.fromEntries(Object.keys(value).sort().map(key => [key, value[key]])) : value);

async function load(url) {
  const link = new globalThis.URL(url, globalThis.location?.href);
  const manifest = link.pathname.endsWith("/release.json");
  const source = JSON.parse(new TextDecoder().decode(await get(url, manifest ? 64_000 : MAX_CATALOG)));
  if (!manifest) return source;
  const { id, ...body } = source;
  const file = body.files?.["catalog.json"];
  if (body.schema !== "local-ai-registry/release/1" || file?.schema !== "local-ai-registry/catalog/4" ||
      !Number.isSafeInteger(file.bytes) || file.bytes < 1 || file.bytes > MAX_CATALOG || !/^[0-9a-f]{64}$/.test(file.sha256) ||
      await sha256(new TextEncoder().encode(JSON.stringify(body, sorted))) !== id) {
    throw new Error("invalid registry release");
  }
  const target = new globalThis.URL("catalog.json", link);
  target.searchParams.set("release", id);
  const bytes = await get(target.href, file.bytes);
  if (bytes.byteLength !== file.bytes || await sha256(bytes) !== file.sha256) throw new Error("registry catalog hash mismatch");
  const cat = JSON.parse(new TextDecoder().decode(bytes));
  if (cat.schema !== file.schema || Object.keys(cat.cards).length !== file.cards || Object.keys(cat.recipes).length !== file.recipes) {
    throw new Error("catalog differs from registry release");
  }
  return cat;
}

const cached = new Map();
/** Load a verified release or a direct custom catalog. Share in-flight requests and retry errors. */
export async function catalog(url = RELEASE_URL) {
  url = String(url);
  const hit = cached.get(url);
  if (hit && Date.now() < hit.expires) return hit.value;
  const entry = { expires: Infinity };
  entry.value = load(url).then((cat) => {
    entry.expires = Date.now() + 300000;
    return cat;
  }).catch((e) => { cached.delete(url); throw e; });
  cached.set(url, entry);
  return entry.value;
}

/** The recommended recipe for a GPU (or null); `all: true` returns the card's top three. */
export async function pick({ gpu, vram, all = false }, cat) {
  cat ??= await catalog();
  const id = detect(cat, gpu, vram);
  if (!id) return all ? [] : null;
  const rs = cat.cards[id].picks.map((k) => ({ key: k, ...cat.recipes[k] }));
  return all ? rs : (rs[0] ?? null);
}

const GPU = { cpu: "", "amd-rocm": "--device /dev/kfd --device /dev/dri", "amd-vulkan": "--device /dev/dri", "intel-xpu": "--device /dev/dri" };
const q = (s) => (/^[\w@%+=:,./-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`);
const value = (s) => /^\$\{[A-Z_][A-Z0-9_]*\}$/.test(s) ? `"${s}"` : q(s);
const files = (w) => (Array.isArray(w.files) ? w.files : w.files ? [w.files] : []).map((f) => ` ${q(f)}`).join("");
const weights = (l) => (Array.isArray(l.weights) ? l.weights : [l.weights]).filter((w) => w && w.repo);
const resources = (l) => {
  const r = l.resources ?? {};
  return [...(r.memoryBytes ? [`--memory ${r.memoryBytes}`] : []), ...(r.memorySwapBytes ? [`--memory-swap ${r.memorySwapBytes}`] : []),
    ...(r.memlockUnlimited ? ['--ulimit memlock=-1:-1'] : []), ...(r.ipcLock ? ['--cap-add IPC_LOCK'] : [])];
};

const pairs = (a, fmt = q) => {
  const args = [];
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = a[i + 1];
    if (x.startsWith("-") && y !== undefined && !y.startsWith("-")) { args.push(`${x} ${fmt(y)}`); i++; } else args.push(fmt(x));
  }
  return args;
};

/** A program on the host. One with pinned packages or weights (MLX, oMLX or llama.cpp on Apple silicon) also downloads
 *  its weights, writes its launcher and raises the GPU wired-memory limit before it starts. */
function hostSteps(l) {
  const env = Object.entries(l.env ?? {}).map(([k, v]) => `${k}=${value(v)}`);
  if (!l.pip && !l.weights?.length) return [{ title: "Install", code: install(l.install) }, { title: "Start the server", code: [...env, ...l.command.map(q)].join(" ") }];
  const out = [l.pip ? { title: "Install the engine", code: `python3 -m pip install ${l.pip.map(q).join(" ")}` } : { title: "Install the engine", code: install(l.install) }];
  if (l.pip && /^https:\/\/\S+\.tar\.gz#sha256=[0-9a-f]{64}$/.test(l.install ?? "")) out.push({ title: "Install the native engine", code: install(l.install) });
  if (l.weights?.length) out.push({ title: "Download the weights", code: l.weights.map((w) => `hf download ${w.repo}${files(w)} \\\n  --revision ${w.revision} \\\n  --local-dir ${w.at}`).join("\n\n") });
  if (l.config) out.push({ title: "Write the launcher", code: `${l.config.at.includes("/") ? `mkdir -p ${l.config.at.replace(/\/[^/]*$/, "")}\n` : ""}cat > ${l.config.at} <<'EOF'\n${l.config.text.trimEnd()}\nEOF` });
  if (l.sysctl) out.push({ title: "Raise the GPU memory limit (resets on reboot)", code: Object.entries(l.sysctl).map(([k, v]) => `sudo sysctl ${k}=${v}`).join("\n") });
  const run = [...env, l.command[0], ...pairs(l.command.slice(1))];
  out.push({ title: "Start the server", code: run.filter(Boolean).join(" \\\n  ") });
  return out;
}

/** The steps to run a recipe by hand: download the weights, write the config, start the container. */
export function steps(r) {
  const l = r.launch, name = (r.key ?? r.model).split("/").pop();
  const src = l.source ? `\n# Full instructions: ${l.source}` : "";
  const out = l.setup ? [{ title: "Set up first", code: `# ${l.setup}${src}` }] : [];
  if (l.kind === "host") return [...out, ...hostSteps(l)];
  let image = l.image;
  if (l.build) {  // an image built from the source's Dockerfile at a pinned commit
    image = `local-ai/${name}`;
    const files = (l.build.dockerfile ?? "Dockerfile").split(" + ");
    out.push({ title: "Build the image", code: [install(`https://github.com/${l.build.repo}/tree/${l.build.commit}`), ...files.map((d) => `docker build -t ${image} -f ${d} .`)].join("\n") });
  }
  const prepared = `~/models/${name}-prepared-${image.slice(-12)}`;
  const mounts = [], dl = [];
  for (const w of weights(l)) {
    const dir = `~/models/${w.repo.split("/")[1]}-${w.revision.slice(0, 8)}`;
    if (w.layout === "hub") { dl.push(`hf download ${w.repo}${files(w)} \\\n  --revision ${w.revision}`); if (!mounts.includes("-v ~/.cache/huggingface:/root/.cache/huggingface")) mounts.push("-v ~/.cache/huggingface:/root/.cache/huggingface"); }  // several hub weights share one cache mount
    else { dl.push(`hf download ${w.repo}${files(w)} \\\n  --revision ${w.revision} \\\n  --local-dir ${dir}`); mounts.push(`-v ${dir}:${w.at}:ro`); }
  }
  if (dl.length) out.push({ title: "Download the weights", code: dl.join("\n\n") });
  if (l.config) {
    out.push({ title: "Write the server config", code: `cat > ${name}.yml <<'EOF'\n${l.config.text.trimEnd()}\nEOF` });
    mounts.push(`-v $PWD/${name}.yml:${l.config.at}:ro`);
  }
  const ep = Array.isArray(l.entrypoint) ? l.entrypoint : l.entrypoint ? [l.entrypoint] : [];
  const args = pairs([...ep.slice(1), ...l.args], value);
  // Docker assigns this many GPUs on each machine. A legacy "all" flag
  // would also expose devices reserved for unrelated services.
  const cards = l.cards === undefined ? 1 : l.cards;
  if (!Number.isSafeInteger(cards) || cards < 1) throw new Error("invalid GPU count");
  const gpu = GPU[l.backend] ?? `--gpus ${cards}`;
  const flags = (l.flags ?? []).filter((x) => !/^\s*(?:--gpus(?:\s|=|$)|gpus\s*:)/.test(x));
  const env = Object.entries(l.env ?? {}).filter(([k]) => k !== "NVIDIA_VISIBLE_DEVICES").map(([k, v]) => `-e ${k}=${value(v)}`);
  if (l.prepare) {
    const options = [...flags, ...resources(l), ...(l.shm ? [`--shm-size ${l.shm}`] : []),
      ...env, ...(ep.length ? [`--entrypoint ${q(ep[0])}`] : [])];
    const prep = ["docker run --rm", l.prepare.gpu === false ? "" : gpu, '--user "$(id -u):$(id -g)"', "-e HOME=/tmp",
      ...options, `-v ${prepared}:${l.prepare.at}`, ...mounts, image, ...[...ep.slice(1), ...l.prepare.args].map(q)];
    out.push({ title: "Prepare the model (first start)", code: `mkdir -p ${prepared}\n` + prep.filter(Boolean).join(" \\\n  ") });
    mounts.unshift(`-v ${prepared}:${l.prepare.at}:ro`);
    if (l.prepare.verifyArgs) out.push({ title: "Verify the prepared model", code: ['docker run --rm', '--user "$(id -u):$(id -g)"', '-e HOME=/tmp',
      ...options, ...mounts, image, ...[...ep.slice(1), ...l.prepare.verifyArgs].map(q)].join(' ') });
  }
  const run = ["docker run --rm", gpu, `-p 8000:${l.port}`, ...flags, ...resources(l), ...(l.shm ? [`--shm-size ${l.shm}`] : []),
    ...env, ...mounts, ...(ep.length ? [`--entrypoint ${q(ep[0])}`] : []), image, ...args];
  out.push({ title: l.machines ? `Start the server on each of the ${l.machines} machines (NODE_RANK 0 to ${l.machines - 1})` : "Start the server", code: run.filter(Boolean).join(" \\\n  ") });
  return out;
}

/** Getting a source: a pinned GitHub tree becomes a clone at that commit. */
function install(url) {
  const m = url.match(/^https:\/\/github\.com\/([\w.-]+)\/([\w.-]+)\/tree\/([0-9a-f]{40})$/);
  if (m) return `git clone https://github.com/${m[1]}/${m[2]} && cd ${m[2]} && git checkout ${m[3]}`;
  const t = url.match(/^(https:\/\/\S+\/([\w.-]+\.tar\.gz))#sha256=([0-9a-f]{64})$/);  // a release archive, checked
  return t ? `curl -L -o ${t[2]} ${t[1]}\necho '${t[3]}  ${t[2]}' | shasum -a 256 -c\ntar xzf ${t[2]}` : `# ${url}`;
}

/** All the steps as one shell script. */
export const command = (r) => steps(r).map((s) => `# ${s.title}\n${s.code}`).join("\n\n");
