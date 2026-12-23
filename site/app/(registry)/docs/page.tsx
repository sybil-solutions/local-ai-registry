import Icon from "@/components/Icon";
import Tour from "@/components/Tour";
import { Support, repo } from "@/components/RegistryUI";
import { listingRows } from "@/lib/configurations";
import { recipes, status } from "@/lib/registry";
const SITE = "https://local.sybilsolutions.ai";

export const metadata = {
  title: "How it works",
  description: "How a recipe is made, checked and run; the file tree; the API and SDK.",
};

const TREE = `registry/                     the source of truth, tiny
  cards/<vendor>/<card>.json        a GPU: name, memory, how to detect it
  engines/<profile>.json            an engine: pinned image, arguments, config
  recipes/<vendor>/<card>/<model>.<engine>.<ctx>k.json
                                    one recipe (~400 bytes): weights, engine, settings, proof
  models.json                       each model: family, release date, what it is for
lab/            make recipes: lab.py (try, convert, render, check), catalog.py
dist/           release manifest, catalog with up to 3 picks per setup, hardware
site/           this website and its API
sdk/            js/ and python/: pick a recipe for a GPU, print the command
app/            local-ai: run a recipe on any Linux
plugin/         what the Omarchy Local AI plugin reads
data/           hardware specifications, source evidence and historical records`;

const RECIPE = `{"model":"qwen3.5-9b",
 "weights":"TheMelonGod/Qwen3.5-9B-exl3@22ef1303062e0f6d0b282440f8c1f685947f4938",
 "engine":"tabbyapi-exl3@0f83e6198dc3",
 "set":{"ctx":65536,"draft":"mtp"},
 "card":"rtx-3070-ti-8gb",
 "proof":[{"at":"2026-09-25","on":"vast","gpu":"RTX 3070 Ti",
           "gates":"load chat reasoning tools context speed","tps":105.3,"prefill":1485}]}`;

export default function Docs() {
  const ids = ["nemotron-3.5-bolt-e4b", "gemma-4-12b", "qwen3.8-27b"];
  const examples = listingRows(
    recipes.filter(
      (r) =>
        r.card === "rtx-3060-12gb" &&
        ids.includes(r.model) &&
        (r.launch.cards ?? 1) === 1 &&
        (r.launch.machines ?? 1) === 1 &&
        status(r).label === "Tested on this card",
    ),
  ).sort((a, b) => ids.indexOf(a.modelId) - ids.indexOf(b.modelId));
  return (
    <main className="how">
      <Tour examples={examples} />
      <section className="guideGroup">
        <h2>Common questions</h2>
        <div>
          <details id="basics" className="faq">
            <summary>
              What is a recipe?
              <Icon name="down" />
            </summary>
            <div>
              A recipe pairs an AI model with a specific hardware setup. It includes the software and settings to use, a
              command to start the model and results from a test run. Check the memory and storage requirements first.
            </div>
          </details>
          <details id="detection" className="faq">
            <summary>
              What can GPU detection see?
              <Icon name="down" />
            </summary>
            <div>
              When you select Detect my GPU, the browser checks which graphics adapter it can see. The result stays in
              this tab. The browser may show integrated graphics or hide the GPU name. It can’t confirm the amount of
              video memory.
            </div>
          </details>
          <details id="memory" className="faq">
            <summary>
              How do I check my GPU and memory?
              <Icon name="down" />
            </summary>
            <div>
              <dl>
                <dt>Windows</dt>
                <dd>Open Task Manager and choose Performance, then GPU. Look for dedicated GPU memory.</dd>
                <dt>Mac</dt>
                <dd>Open About This Mac and check the chip and unified memory.</dd>
                <dt>Linux</dt>
                <dd>Check Graphics in your system information. Your GPU vendor’s utility can show the video memory.</dd>
              </dl>
            </div>
          </details>
          <details id="missing" className="faq">
            <summary>
              What if my GPU has no recipes?
              <Icon name="down" />
            </summary>
            <div>
              You may still be able to run local models. Select Add support and enter your GPU name and memory in the
              Local AI Registry’s GitHub form. You can also volunteer to run the checks.
              <br />
              <Support />
            </div>
          </details>
          <details id="context" className="faq">
            <summary>
              What does context mean?
              <Icon name="down" />
            </summary>
            <div>
              Context is how much information the model can work with at once. Your instructions, conversation and the
              reply all take up space. A larger context can hold longer documents and usually needs more memory.
            </div>
          </details>
          <details id="speed" className="faq">
            <summary>
              How do I compare speeds?
              <Icon name="down" />
            </summary>
            <div>
              <p>
                Tokens per second (tok/s) measures how fast a model writes. A token can be a word, part of a word or
                punctuation. Higher numbers mean faster output.
              </p>
              <p>
                Compare the same model on the same number of devices. Top speed is the fastest result for that hardware
                across all models and setups, including runs with multiple devices. A dash means no speed was recorded.
              </p>
            </div>
          </details>
          <details id="evidence" className="faq">
            <summary>
              What do the testing notes mean?
              <Icon name="down" />
            </summary>
            <div>
              <dl>
                <dt>Tested on this card</dt>
                <dd>The setup passed all six checks on the listed hardware.</dd>
                <dt>Sibling test</dt>
                <dd>The run used a similar device. Your results may differ.</dd>
                <dt>Earlier checks</dt>
                <dd>The setup passed an older test that checked loading and chat.</dd>
                <dt>Reported result</dt>
                <dd>The result comes from a contributor or publisher. Open the recipe to see the source.</dd>
              </dl>
            </div>
          </details>
          <details id="checks" className="faq">
            <summary>
              How are recipes tested?
              <Icon name="down" />
            </summary>
            <div>
              <p>
                A full test checks six things on the same setup. Each recipe tells you which checks it passed and what
                hardware was used.
              </p>
              <div className="table-wrap">
                <table className="t">
                  <thead>
                    <tr>
                      <th>Gate</th>
                      <th>Requirement</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td className="key">load</td>
                      <td className="dim">The server lists the model within an hour</td>
                    </tr>
                    <tr>
                      <td className="key">chat</td>
                      <td className="dim">A plain question gets an answer that ends on its own</td>
                    </tr>
                    <tr>
                      <td className="key">reasoning</td>
                      <td className="dim">The thinking comes back separately, and 17 × 23 is answered 391</td>
                    </tr>
                    <tr>
                      <td className="key">tools</td>
                      <td className="dim">
                        A weather tool is called with the right city, and its result is used in the reply
                      </td>
                    </tr>
                    <tr>
                      <td className="key">context</td>
                      <td className="dim">A code planted in a prompt filling 85% of the window is recalled</td>
                    </tr>
                    <tr>
                      <td className="key">speed</td>
                      <td className="dim">
                        Decode over the first 30 seconds of an answer is at least 15 tok/s. No answer is ever cut short.
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </details>
        </div>
      </section>
      <section className="guideGroup">
        <h2>For developers</h2>
        <div>
          <details id="recipe" className="faq">
            <summary>
              Recipe file format
              <Icon name="down" />
            </summary>
            <div>
              <pre className="code">{RECIPE}</pre>
              <dl className="kv" style={{ marginTop: 18 }}>
                <dt>weights</dt>
                <dd>A Hugging Face repo at an exact commit.</dd>
                <dt>engine</dt>
                <dd>
                  A profile in <code>registry/engines/</code>, pinned to its container image digest.
                </dd>
                <dt>set</dt>
                <dd>Only the settings that differ from the profile&apos;s defaults.</dd>
                <dt>proof</dt>
                <dd>
                  The runs it passed: where, on what GPU, which checks, and the speed measured.{" "}
                  <b className="warm">Sibling</b> means it ran on the same chip family because nobody rents this card;{" "}
                  <b className="dim">earlier check</b> means it passed the older acceptance and is waiting for a full
                  run.
                </dd>
              </dl>
            </div>
          </details>
          <details id="registry" className="faq">
            <summary>
              Registry structure
              <Icon name="down" />
            </summary>
            <div>
              <pre className="code tree">{TREE}</pre>
            </div>
          </details>
          <details id="api" className="faq">
            <summary>
              API endpoints
              <Icon name="down" />
            </summary>
            <div>
              <div className="table-wrap">
                <table className="t">
                  <thead>
                    <tr>
                      <th>Endpoint</th>
                      <th>Returns</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td className="key">
                        <code>GET /api/v2/release.json</code>
                      </td>
                      <td className="dim">
                        Release ID, selection policy, file sizes and SHA-256 hashes of the exact downloads
                      </td>
                    </tr>
                    <tr>
                      <td className="key">
                        <code>GET /api/v2/hardware.json</code>
                      </td>
                      <td className="dim">Hardware specifications and sources, including devices without recipes</td>
                    </tr>
                    <tr>
                      <td className="key">
                        <code>GET /api/v2/catalog.json</code>
                      </td>
                      <td className="dim">Everything: every GPU, its picks, every recipe with its rendered launch</td>
                    </tr>
                    <tr>
                      <td className="key">
                        <code>GET /api/v2/gpus/&lt;gpu&gt;.json</code>
                      </td>
                      <td className="dim">One GPU and its top recipes, launches included</td>
                    </tr>
                    <tr>
                      <td className="key">
                        <code>GET /api/v2/pick?gpu=RTX%203090&amp;vram=24</code>
                      </td>
                      <td className="dim">
                        Release ID, recommended single-card recipe and alternatives. A known GPU with only multi-card
                        setups returns a null recipe.
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <pre
                className="code"
                style={{ marginTop: 18 }}
              >{`curl -s "${SITE}/api/v2/pick?gpu=RTX%204090&vram=24" | jq .recipe.launch.image`}</pre>
            </div>
          </details>
          <details id="sdk" className="faq">
            <summary>
              SDK examples
              <Icon name="down" />
            </summary>
            <div>
              <pre className="code">{`// JavaScript (sdk/js): no dependencies
import { pick, command } from "@sybilsolutions/local-ai";
const r = await pick({ gpu: "NVIDIA GeForce RTX 4090", vram: 24 });
console.log(command(r));

# Python (sdk/python): standard library only
from local_ai_registry import pick, command
print(command(pick(gpu="NVIDIA GeForce RTX 4090", vram=24)))`}</pre>
            </div>
          </details>
        </div>
      </section>
      <a className="registrySource" href={repo}>
        <Icon name="github" /> Local AI Registry on GitHub ↗
      </a>
    </main>
  );
}
