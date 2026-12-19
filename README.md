# Local AI registry

**https://local.sybilsolutions.ai**

Find a model for your hardware and the steps to run it. Lab recipes carry six checks for loading, chat, reasoning, tools, context and decode speed. The catalog also labels legacy runs, sibling-card tests and publisher reports.

## Run a release locally

For an offline copy, extract the verified `local-ai-server.zip` from the
[main CI artifact](docs/releases.md#ci-and-distribution) and run `node server.mjs`
inside `local-ai-server`. The [standalone guide](docs/standalone.md) includes
examples for the desktop app and both SDKs.

With Node 22.18+ and this checkout, `make serve` starts the read-only API on loopback.
It needs no database, GPU, npm install or network connection. In a second terminal, try

```sh
curl -fsS http://127.0.0.1:8787/api/v2/release.json
curl -fsS 'http://127.0.0.1:8787/api/v2/pick?gpu=RTX%203090&vram=24'
```

Set `LOCAL_AI_REGISTRY=http://127.0.0.1:8787/api/v2/release.json` in the desktop app
or pass that URL to either SDK's `catalog()`. See [releases](docs/releases.md)
to build from source, verify an archive, deploy or roll back.

```
registry/                      the source of truth, tiny
  cards/<vendor>/<card>.json          a GPU: name, memory, how programs detect it
  engines/<profile>.json              an engine template: pinned image, arguments, config, defaults
  launches/<name>.json                a launch frozen exactly as it was validated (one recipe each, until a lab run replaces it)
  recipes/<vendor>/<card>/<model>.<engine>.<context>k[.<n>x].json   (n = cards in the setup)
                                      one recipe (~400 bytes): weights, engine, settings, proof
  models.json                         each model: family, release date, what it is for
lab/            run, check and publish recipes (lab.py try | convert | render | check); digest.py: the Monday report
dist/           release.json, catalog.json (up to 3 picks per setup), hardware.json
site/           local.sybilsolutions.ai and its API (static, on Cloudflare Pages)
sdk/            js/ and python/: pick a recipe for a GPU, print the command
app/            local-ai: run a recipe on any Linux, from a terminal or a status bar
plugin/         what the Omarchy Local AI plugin reads (paths are fixed)
data/           hardware specifications, source evidence and historical records
docs/           design.md
```

## A recipe

`registry/recipes/nvidia/rtx-3070-ti-8gb/qwen3.5-9b.tabbyapi.64k.json`:

```json
{"model":"qwen3.5-9b","weights":"TheMelonGod/Qwen3.5-9B-exl3@22ef1303062e0f6d0b282440f8c1f685947f4938",
 "engine":"tabbyapi-exl3@0f83e6198dc3","set":{"ctx":65536,"draft":"mtp"},"card":"rtx-3070-ti-8gb",
 "proof":[{"at":"2026-09-25","on":"vast","gpu":"RTX 3070 Ti","gates":"load chat reasoning tools context speed",
           "tps":105.3,"prefill":1485,"served":"Qwen3.5-9B-exl3-22ef1303","log":"sha256:6fc6fe2e6f2cead9"}]}
```

- `weights`: a Hugging Face repo at a full commit.
- `engine`: a profile in `registry/engines/`, pinned to its image digest.

A launch with a reproducible failure can be withdrawn by prepending a proof with
`withdrawn: true`, its source URL and reason. Catalogs and plugin exports omit it;
historical proofs and recipe IDs stay in source. Requalify the exact launch with
a fresh passing lab proof before offering it again.
- `set`: only the settings that differ from the profile's defaults.
- `proof`: the latest passing runs. A proof marked `proxy` was run on the sibling card it names; one marked `legacy` passed the older acceptance (load and chat) and is waiting for a full run.

`python3 lab/lab.py render <recipe>` prints the full launch: image, arguments, config file, weights location, port.

A launch that keeps weights in system RAM or reads them from disk while serving also states what the host needs besides the card, and the plugin offers it only where the machine has it:

```json
"needs": {"host_ram_gb": 75, "disk_gb": 85.14, "fast_storage": "nvme"}
```

`host_ram_gb` is the required free system RAM: the measured fall in MemAvailable from before the start to its lowest point while the lab gates run, rounded up with any documented safety headroom (not the weight file sizes; the plugin compares it with MemAvailable). `disk_gb` is the space for the weights, and `fast_storage: "nvme"` means the weights directory must be on a local NVMe SSD. `lab.py check` validates it; plugin exports carry it.

## Prepared weights and container resources

The v3 plugin contract carries `prepare: {at, args, verifyArgs, gpu, sizeGb}` and
`resources: {memoryBytes, memorySwapBytes, memlockUnlimited, ipcLock}`. Preparation
uses the serving image, environment and resource limits. Raw inputs remain read-only;
verification mounts every input and generated output read-only and receives no GPU.
`memorySwapBytes` is Docker's total memory plus swap limit; equal memory and swap
values disable swap. Arbitrary Docker flags remain excluded from plugin exports.

The plugin stages generated packs privately, verifies them with the pinned image,
and publishes them atomically under a hash of the complete preparation contract.
It verifies every reuse. Stop retains completed packs; Forget removes only managed,
unused downloads. Disk eligibility counts missing generated output separately from
verified raw inputs. The by-hand SDK steps carry these same resource and verification
arguments; they do not implement the plugin's managed lifecycle.

Typed launches require a passing proof bound to the full rendered `launch_sha256`.
Changing the image, inputs, environment, resources or preparation requires new
acceptance evidence. v2 excludes any recipe requiring preparation or typed resources
rather than silently dropping those requirements. This contract adds no new qualified
hardware recipes by itself; fidelity, exact-image lab gates and promotion remain separate.

Environment names use case-sensitive identifiers (`[A-Za-z_][A-Za-z0-9_]*`),
including Intel's mixed-case runtime guards. Values must be strings without NUL;
this does not admit arbitrary Docker options.

### Intel Arc Pro B70 host-RAM offload

`intel/intel-arc-pro-b70-32gb/qwen3.8-flash-next.sglang.64k` runs
Qwen3.8-Flash-Next EXL3 3.05 bpw on one 32 GB B70. Routed experts and the complete
n-gram table stay in host USM RAM; the GPU uses an expert cache without dropping
expert picks. It requires **128 GB available host RAM**, including conservative
headroom, and **85.14 GB disk** for the pinned weights. NVMe is not required.

The launch limits context to 65,536 tokens, uses a private 64 GiB shared-memory
mount and a 128 GiB container memory limit with swap disabled. Intel driver-owned
host allocations are not fully reflected in Docker's memory counter: eligibility
uses host MemAvailable, not the container counter. It needs no host IPC,
unconfined seccomp or privileged container. Vision is image-only; this pinned
image has no video decoder. The exact launch, image and weights are bound to its
lab proof; Omarchy Local AI's v3 catalog preserves the resource requirements.

## Running a recipe

Every program runs one the same way:

1. Download the weights at the pinned commit.
2. Write the config file.
3. Start the image on a bridge network with the card passed through (`--gpus` on NVIDIA, the render node on AMD and Intel).
4. Put the [gateway](https://github.com/sybil-solutions/local-ai-images) in front, which serves the OpenAI, Anthropic and Responses APIs.

## Browsing models and hardware

[Models](https://local.sybilsolutions.ai/models/) and
[hardware](https://local.sybilsolutions.ai/hardware/) are full-text searchable.
Directories and configurations use the original padded card layout: two columns
on wide screens, one on small screens. Every view has a "Sort by" control and
direction toggle; numbers start largest-first and unknown values stay last.
Each model has a `/models/<id>/` page with its rendered Hugging Face model card
and every recorded hardware configuration. Hardware pages at `/gpu/<id>/`
show original-source photos, specifications and configuration cards by model.
Photo captions link the original manufacturer page and explicitly label
representative family or chassis images.
Hardware directory cards use self-hosted NVIDIA, AMD, Intel and Apple logos
from [Simple Icons 16.0.0](https://github.com/simple-icons/simple-icons/tree/16.0.0/icons).
Generic CPU hardware keeps a neutral CPU badge rather than inventing a manufacturer.
Original product photos and their attribution remain on hardware detail pages.

Configuration cards distinguish card count, machine count, total memory and
documented host RAM, disk/NVMe and logical-CPU requirements. Each card shows
separate decode, prefill and context tiles, plus the selected recipe's evidence.
The recipe picker shows the selected recipe's engine and weight format; its
options name engine, format and context. Selecting a recipe changes its decode,
prefill, context, evidence and command together, and Command opens that exact
command within the card with a copy button and a link to the full recipe.
Unknown measurements show "—" and sort after recorded measurements.
Configuration search also matches exact token counts, with or without thousands
separators, as well as the short context labels shown in the picker.
The command is one Bash invocation containing the existing SDK's pinned steps;
engine prerequisites and source-specific setup still apply. Multi-machine
recipes run on each machine with its documented rank and network settings.

Model cards are public Hugging Face README snapshots pinned to their source
commit, cached in `site/lib/model-cards.data.json` and sanitized during the
static build. Missing catalog model links are resolved from verified upstream
metadata or matching public repositories, with provenance shown on the page.
The build reads committed snapshots offline. From `site/`, run
`npm run refresh:cards` for newly used cards or `npm run refresh:cards -- --refresh`
for all of them. Review the changed snapshots before committing.
Hardware image provenance lives in `site/lib/hardware-photos.json`; add the
original-source image and its attribution there when adding hardware.

## Adding or updating a recipe

Preview one launch or an entire plan with no rental or network access.

```sh
python3 lab/lab.py try nvidia/Qwen3.8-27B-NVFP4@482ca0f3832238542f8f5295dde86b5f22711d80 \
  --model qwen3.8-27b --engine vllm --card rtx-pro-6000-blackwell-96gb --set ctx=262144 --dry-run
python3 lab/campaign.py lab/plans/vllm-nvfp4.txt --engine vllm --jobs 2 --dry-run
```

Removing `--dry-run` starts paid Vast rentals by default. A single `try` also supports
RunPod or `--on endpoint --endpoint <url>` for your own server. Use the latter for
multi-card setups. The lab records each attempt and writes a recipe only after
the six gates pass. `lab.py convert <card>` retests a legacy recipe.

A campaign validates all lines before starting, rejects conflicting writes and
reuses only exact passing direct launches. Review the plan when upgrading.
Old proofs without a matching launch hash now queue a new run. Use `--rerun`
to repeat even exact matches. Each attempt has separate child logs and
`jobs.jsonl` in `lab/runs/campaign-*/`. A failed child fails the campaign.
Run `make` and `make check` before opening a pull request.

### Measuring concurrent requests

The six gates qualify a launch. A separate [streaming sweep](docs/sweeps.md)
measures simultaneous requests on that same endpoint. It records aggregate
decode, wall-clock throughput and time to first token at C1, C2, C4 and C8
up to the launch's capacity. The catalog includes only verified summaries.
The [agent skill](.agents/skills/local-ai-recipe/SKILL.md) covers the full
workflow, including when to keep a separate hardware variant.

After committing, run `make check-submission BASE=origin/main` in a clean
checkout. It checks generated files, Linux client behavior, changes to picks,
image provenance, both SDKs and the static site. New container digests require
access to their attestations. No GPU or rental is involved in this check.

### Tuning it first: the inference-optimisation skill

The lab checks that a launch works and how fast it is. It does not find the fast settings. For that there is the
[inference-optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill), an agent skill
(Claude Code, Codex, or any model through its `PROMPT.md`) that hill-climbs a model server on your own machine:

- it works out the ceiling first (decode from memory bandwidth, prefill from compute), so you know how far a result is from the limit;
- it changes one setting at a time and keeps it only if it beats the control runs on both sides of it;
- a new best only counts once it passes a long-context retrieval check, under your memory cap.

```bash
git clone https://github.com/sybil-solutions/inference-optimisation-skill
mkdir -p ~/.claude/skills && cp -r inference-optimisation-skill/skills/inference-optimisation ~/.claude/skills/
```

Then ask your agent, for example, "hill-climb decode and prefill for the model on :8000 under a 40 GiB cap".

The skill ends where this registry starts. Whichever side you come from, a tuned server becomes a recipe the same way:

1. **Freeze the launch you benchmarked** in `registry/launches/<id>.json`: the same arguments and environment, weights as `<repo>@<full commit>`, and the engine pinned. A container image is pinned by digest and has to come from a builder `lab/image_trust.py` admits. A program on the host (`"kind": "host"`) is pinned by source commit or by a download with its sha256, and listens on `127.0.0.1`.
2. **Run the lab against the running server:** `python3 lab/lab.py try <repo>@<commit> --model <id> --engine <launch id> --card <card> --on endpoint --endpoint http://127.0.0.1:<port> --gpu "<your GPU>"`. It runs the six checks and, if all pass, writes the recipe and a run record under `lab/runs/`.
3. **Commit both exactly as written** (`git add -f lab/runs/<file>.json`; that folder is git-ignored). The proof's `log` is a hash of the record, so an edited record, or a launch changed after the run, no longer matches and the run has to be repeated.
4. **Give a fine-tune or an abliterated build its own model** in `registry/models.json`, not the base model's id.
5. **Put the evidence** (the skill's `PLAN.md`, `THEORY.md` and ledger, and build and server logs) under `data/sources/<name>/`, run `make` and `make check`, and open a pull request.

The lab's speed is single-user decode over the first 30 seconds of one streamed answer, counted with the tokenizer; the skill's harness reports medians of several runs. Say which number is which in the pull request.

### Bounties

Cards and models without a tested recipe carry a **$50 bounty**: [open bounties](https://github.com/sybil-solutions/local-ai-registry/issues?q=is%3Aissue+is%3Aopen+label%3Abounty).
Claim one with `/attempt`, run it with the [recipe kit](https://github.com/sybil-solutions/local-ai-recipe-kit), and open one PR with the recipe `lab.py try --on endpoint` wrote and the kit's submission file under [`data/sources/recipe-kit/<card id>/`](data/sources/recipe-kit/README.md).
The rules are in [BOUNTIES.md](https://github.com/sybil-solutions/.github/blob/main/BOUNTIES.md); every PR follows [CONTRIBUTING](https://github.com/sybil-solutions/.github/blob/main/CONTRIBUTING.md).

## Using it

- **Omarchy Local AI 6.10+** reads `plugin/v3/recipes.json`; older versions retain the independent v2 export and cache.
- **Anything else** reads `dist/catalog.json` (or https://local.sybilsolutions.ai/api/v2/catalog.json): `cards.<card>.picks` lists recipe keys for one card, first one recommended; `cards.<card>.setups` does the same for each setup (one card, several cards in one machine, several machines); and `recipes.<key>.launch` is the rendered launch. The SDKs in `sdk/` do the matching for you.
