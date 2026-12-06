#!/bin/sh
# Both SDKs agree on every card: the right card for its driver name, and the same steps.
set -e
cd "$(dirname "$0")/.."
python3 - <<'PY'
import json, os, shlex, subprocess, sys
sys.path.insert(0, "sdk/python")
import local_ai_registry as L
cat = json.load(open("dist/catalog.json"))
# Identical driver names need memory to distinguish 10 and 12 GB variants.
variants = {"cards": {
    "rtx-3080-10gb": {"name": "GeForce RTX 3080", "vram_gb": 10},
    "rtx-3080-12gb": {"name": "GeForce RTX 3080", "vram_gb": 12},
    "rtx-3080-ti-12gb": {"name": "GeForce RTX 3080 Ti", "vram_gb": 12}}}
cases = [["NVIDIA GeForce RTX 3080", 10, "rtx-3080-10gb"],
         ["NVIDIA GeForce RTX 3080", 12, "rtx-3080-12gb"],
         ["NVIDIA GeForce RTX 3080", 11.8, "rtx-3080-12gb"],
         ["NVIDIA GeForce RTX 3080 Ti", 12, "rtx-3080-ti-12gb"],
         ["NVIDIA GeForce RTX 3080", None, "rtx-3080-10gb"],
         ["NVIDIA GeForce RTX 3080 Laptop GPU", 12, None],
         ["NVIDIA GeForce RTX 3080 Mobile", 10, None],
         ["NVIDIA GeForce RTX 3080 Max-Q", 10, None]]
for gpu, memory, expected in cases:
    assert L.detect(variants, gpu, memory) == expected, (gpu, memory, expected)
variant_js = subprocess.run(["node", "--input-type=module", "-e", '''
import {readFileSync} from "node:fs"; import {detect} from "./sdk/js/index.js";
const {variants, cases} = JSON.parse(readFileSync(0, "utf8"));
for (const [gpu, memory, expected] of cases) {
  if (detect(variants, gpu, memory) !== expected) throw new Error(`${gpu}: ${memory}`);
}
'''], input=json.dumps({"variants": variants, "cases": cases}), text=True, check=True)
names = {i: c["name"] for i, c in cat["cards"].items()}
for i, c in cat["cards"].items():
    got = L.detect(cat, "NVIDIA GeForce " + c["name"] if c["vendor"] == "nvidia" else c["name"], c["vram_gb"])
    assert got == i, (i, got)
js = subprocess.run(["node", "--input-type=module", "-e", """
import { readFileSync } from "node:fs"; import { detect, steps } from "./sdk/js/index.js";
const cat = JSON.parse(readFileSync("dist/catalog.json"));
const out = {}; for (const [i, c] of Object.entries(cat.cards)) out[i] = [detect(cat, c.name, c.vram_gb), c.setups.flatMap((s) => [...s.picks, ...s.more]).map((k) => steps({ key: k, ...cat.recipes[k] }))];
console.log(JSON.stringify(out));"""], capture_output=True, text=True, check=True).stdout
n = 0
for i, (got, sts) in json.loads(js).items():
    assert got == i, (i, got)
    for k, st in zip([k for s in cat["cards"][i]["setups"] for k in s["picks"] + s["more"]], sts):
        assert st == L.steps({"key": k, **cat["recipes"][k]}), f"js and python steps differ for {k}"
        if cat["recipes"][k]["launch"].get("backend") == "cpu":
            command = st[-1]["code"]
            assert "--gpus" not in command and "--device" not in command, f"CPU launch requires a GPU for {k}"
        launch = cat["recipes"][k]["launch"]
        weights = launch.get("weights") or []
        weights = weights if isinstance(weights, list) else [weights]
        downloads = [shlex.split(cmd.replace("\\\n", "")) for step in st if step["title"] == "Download the weights" for cmd in step["code"].split("\n\n")]
        for w, argv in zip(weights, downloads):
            files = w.get("files") or []
            files = files if isinstance(files, list) else [files]
            assert argv[:3] == ["hf", "download", w["repo"]], (k, argv)
            assert argv[3:argv.index("--revision")] == files, f"download ignores selected files for {k}"
        if launch.get("prepare"):
            prep = next(s["code"] for s in st if s["title"] == "Prepare the model (first start)")
            argv = shlex.split(prep.split("\n", 1)[1].replace("\\\n", ""))
            image_index = argv.index(launch["image"])
            assert argv[image_index + 1:] == launch["prepare"]["args"], k
            mounts = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"]
            output = next(m for m in mounts if m.endswith(":" + launch["prepare"]["at"]))
            assert output + ":ro" in st[-1]["code"], f"prepared model missing from serving mounts for {k}"
            assert all(m.endswith(":ro") for m in mounts if m != output), f"preparation can modify input weights for {k}"
        n += 1
# Execute only a synthetic command against a shell function, never the Docker daemon.
fixture = {"model": "node-template", "launch": {"image": "example.invalid/server:fixture", "backend": "cpu",
    "weights": [], "port": 8000, "args": ["--node-rank", "${NODE_RANK}", "--literal", "$(printf executed)"],
    "env": {"VLLM_HOST_IP": "${NODE_IP}", "NOTE": "${NOTE}"}}}
py_steps = L.steps(fixture)
js_steps = json.loads(subprocess.run(["node", "--input-type=module", "-e",
    'import {readFileSync} from "node:fs"; import {steps} from "./sdk/js/index.js"; console.log(JSON.stringify(steps(JSON.parse(readFileSync(0,"utf8")))));'],
    input=json.dumps(fixture), capture_output=True, text=True, check=True).stdout)
assert py_steps == js_steps
script = 'docker() { printf "%s\\n" "$@"; };\n' + py_steps[-1]["code"]
argv = subprocess.run(["sh", "-c", script], env={**os.environ, "NODE_RANK": "1", "NODE_IP": "192.0.2.1", "NOTE": "$(printf injected)"},
    capture_output=True, text=True, check=True).stdout.splitlines()
assert argv[argv.index("--node-rank") + 1] == "1", argv
assert "VLLM_HOST_IP=192.0.2.1" in argv, argv
assert "NOTE=$(printf injected)" in argv and argv[-1] == "$(printf executed)", argv
# Typed offload commands preserve execution constraints in both SDKs.
fixture = {"model": "typed-pack", "launch": {"image": "example.invalid/server@sha256:" + "a"*64,
    "backend": "nvidia", "weights": [{"repo": "fixture/raw", "revision": "b"*40, "at": "/models/raw"}],
    "port": 8000, "args": ["serve"], "entrypoint": ["python3", "/engine.py"], "shm": "8g",
    "env": {"MODE": "exact", "NVIDIA_VISIBLE_DEVICES": "all"},
    "resources": {"memoryBytes": 59055800320, "memorySwapBytes": 59055800320, "memlockUnlimited": True, "ipcLock": True},
    "prepare": {"at": "/models", "args": ["prepare"], "verifyArgs": ["verify-pack"], "gpu": False, "sizeGb": 117}}}
py_steps = L.steps(fixture)
js_steps = json.loads(subprocess.run(["node", "--input-type=module", "-e",
    'import {readFileSync} from "node:fs"; import {steps} from "./sdk/js/index.js"; console.log(JSON.stringify(steps(JSON.parse(readFileSync(0,"utf8")))));'],
    input=json.dumps(fixture), capture_output=True, text=True, check=True).stdout)
assert py_steps == js_steps
for step in py_steps[1:]:
    argv = shlex.split(step['code'].split("\n", 1)[-1].replace("\\\n", "")) if step['title'].startswith('Prepare') else shlex.split(step['code'].replace("\\\n", ""))
    assert "59055800320" in argv and "memlock=-1:-1" in argv and "IPC_LOCK" in argv
    assert "MODE=exact" in argv and "8g" in argv and "python3" in argv
    assert argv[argv.index(fixture['launch']['image'])+1:] == ["/engine.py", {"Prepare the model (first start)": "prepare", "Verify the prepared model": "verify-pack", "Start the server": "serve"}[step['title']]]
    mounts = [argv[i+1] for i, value in enumerate(argv) if value == '-v']
    assert any(m.endswith(':/models/raw:ro') for m in mounts)
    if step['title'] != 'Start the server':
        assert '--gpus' not in argv and '--device' not in argv and 'NVIDIA_VISIBLE_DEVICES=all' not in argv
    if step['title'] == 'Verify the prepared model':
        assert all(m.endswith(':ro') for m in mounts)
print(f"sdk ok: {len(cat['cards'])} cards, {n} recipes, js and python agree")
# A native binary and its Python adapter both need installation.
fixture = {"model": "native-fixture", "launch": {"kind": "host", "pip": ["tokenizers==0.22.2"],
    "install": "https://example.invalid/engine.tar.gz#sha256=" + "a" * 64,
    "command": ["python3", "adapter.py"], "weights": [], "config": {"at": "adapter.py", "text": "print('ready')"}}}
py_steps = L.steps(fixture)
js_steps = json.loads(subprocess.run(["node", "--input-type=module", "-e",
    'import {readFileSync} from "node:fs"; import {steps} from "./sdk/js/index.js"; console.log(JSON.stringify(steps(JSON.parse(readFileSync(0,"utf8")))));'],
    input=json.dumps(fixture), capture_output=True, text=True, check=True).stdout)
assert py_steps == js_steps
assert "pip install tokenizers==0.22.2" in py_steps[0]["code"]
assert "shasum -a 256 -c" in py_steps[1]["code"] and "tar xzf" in py_steps[1]["code"]
assert py_steps[2]["title"] == "Write the launcher"
# Two weights in one Hugging Face cache mount it once (docker refuses a duplicate mount point).
fixture = {"model": "hub-pair", "launch": {"image": "example.invalid/server:fixture", "backend": "cpu", "port": 8000, "args": [],
    "weights": [{"repo": "fixture/model", "revision": "b" * 40, "at": "/root/.cache/huggingface", "layout": "hub"},
                {"repo": "fixture/draft", "revision": "c" * 40, "at": "/root/.cache/huggingface", "layout": "hub"}]}}
py_steps = L.steps(fixture)
js_steps = json.loads(subprocess.run(["node", "--input-type=module", "-e",
    'import {readFileSync} from "node:fs"; import {steps} from "./sdk/js/index.js"; console.log(JSON.stringify(steps(JSON.parse(readFileSync(0,"utf8")))));'],
    input=json.dumps(fixture), capture_output=True, text=True, check=True).stdout)
assert py_steps == js_steps
assert py_steps[-1]["code"].count("/root/.cache/huggingface") == 1, py_steps[-1]["code"]
# Cards whose 1-card picks are empty (e.g. multi-card-only cards) return None/null, not IndexError/undefined.
empty_cat = {"cards": {"multi-only-141gb": {"name": "H200 NVL", "vram_gb": 141, "picks": []}}, "recipes": {}}
assert L.pick("H200 NVL", 141, cat=empty_cat) is None
assert L.pick("H200 NVL", 141, all=True, cat=empty_cat) == []
for card_id, c in cat["cards"].items():
    if not c.get("picks"):
        assert L.pick(c["name"], c["vram_gb"], cat=cat) is None, card_id
subprocess.run(["node", "--input-type=module", "-e", """
import { readFileSync } from "node:fs"; import { pick } from "./sdk/js/index.js";
const emptyCat = { cards: { "multi-only-141gb": { name: "H200 NVL", vram_gb: 141, picks: [] } }, recipes: {} };
if ((await pick({ gpu: "H200 NVL", vram: 141 }, emptyCat)) !== null) throw new Error("JS pick should return null for empty picks");
if ((await pick({ gpu: "H200 NVL", vram: 141, all: true }, emptyCat)).length !== 0) throw new Error("JS pick(all:true) should return []");
const cat = JSON.parse(readFileSync("dist/catalog.json", "utf8"));
for (const [id, c] of Object.entries(cat.cards)) {
  if (!c.picks?.length && (await pick({ gpu: c.name, vram: c.vram_gb }, cat)) !== null) throw new Error(`JS pick returned non-null for ${id}`);
}
"""], check=True)
# With a model, both SDKs give that model's default on the card (the first of its recipes there), every recipe of it
# with all, and nothing for a model the card does not have.
for card_id, c in cat["cards"].items():
    for m in c.get("models") or []:
        assert L.pick(c["name"], c["vram_gb"], cat=cat, model=m["model"])["key"] == m["default"] == m["recipes"][0], (card_id, m["model"])
        assert [r["key"] for r in L.pick(c["name"], c["vram_gb"], all=True, cat=cat, model=m["model"])] == m["recipes"], (card_id, m["model"])
    assert L.pick(c["name"], c["vram_gb"], cat=cat, model="no-such-model") is None, card_id
    assert [m["default"] for m in (c.get("models") or [])[:3]] == c["picks"], card_id
subprocess.run(["node", "--input-type=module", "-e", """
import { readFileSync } from "node:fs"; import { pick } from "./sdk/js/index.js";
const cat = JSON.parse(readFileSync("dist/catalog.json", "utf8"));
for (const [id, c] of Object.entries(cat.cards)) {
  for (const m of c.models ?? []) {
    const one = await pick({ gpu: c.name, vram: c.vram_gb, model: m.model }, cat);
    if (one?.key !== m.default) throw new Error(`JS pick(model) is not the default: ${id} ${m.model}`);
    const every = await pick({ gpu: c.name, vram: c.vram_gb, model: m.model, all: true }, cat);
    if (every.map((r) => r.key).join() !== m.recipes.join()) throw new Error(`JS pick(model, all) differs: ${id} ${m.model}`);
  }
  if ((await pick({ gpu: c.name, vram: c.vram_gb, model: "no-such-model" }, cat)) !== null) throw new Error(`JS pick(unknown model) is not null: ${id}`);
}
"""], check=True)
# Python catalog() sends a User-Agent header so proxies/CDNs that reject Python-urllib do not return 403.
import io, unittest.mock
seen_req = []
class _FakeResp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): pass
def _fake_urlopen(req, timeout=None):
    seen_req.append(req)
    return _FakeResp(b'{"cards":{},"recipes":{}}')
with unittest.mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
    L.catalog("https://example.invalid/ua-test.json")
assert len(seen_req) == 1 and isinstance(seen_req[0], L.urllib.request.Request)
assert seen_req[0].get_header("User-agent"), "catalog() must send a User-Agent header"
PY
# The JS catalog is cached per URL, one shared fetch while it is in flight: a failed fetch is retried, each URL keeps its own.
node --input-type=module -e '
import { catalog } from "./sdk/js/index.js";
const calls = [];
globalThis.fetch = async (url) => {
  calls.push(url);
  if (calls.length === 1) throw new Error("offline");
  if (calls.length === 2) return { ok: false, status: 503 };
  return { ok: true, json: async () => ({ url }) };
};
const fails = async () => { try { await catalog(); } catch { return true; } return false; };
if (!(await fails()) || !(await fails())) throw new Error("a failed fetch should reject");
if ((await catalog()).url === undefined || calls.length !== 3) throw new Error("a failed fetch is cached");
await catalog();
if (calls.length !== 3) throw new Error("a loaded catalog is fetched again");
const other = "https://example.invalid/other.json";
if ((await catalog(other)).url !== other) throw new Error("another URL returns the first catalog");
if ((await catalog()).url === other || (await catalog(other)).url !== other || calls.length !== 4) throw new Error("the cache keeps only the latest URL");
const same = await Promise.all([catalog("https://example.invalid/third.json"), catalog("https://example.invalid/third.json")]);
if (same[0] !== same[1] || calls.length !== 5) throw new Error("concurrent calls for one URL should share one fetch");
'
echo "sdk ok: catalog cache retries failures and keys by URL"
