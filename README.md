# Local AI registry

**https://local.sybilsolutions.ai**

The model to run on your GPU, and exactly how to run it. A tested recipe is the output of a run that passed six checks on that card: it loads, chats, reasons, calls tools, holds its context window, and decodes at 15 tok/s or more. A recipe that has not passed them says so (an earlier check, or reported by its publisher) and never leads a card that has a tested one.

```
registry/                      the source of truth, tiny
  cards/<vendor>/<card>.json          a GPU: name, memory, how programs detect it
  engines/<profile>.json              an engine template: pinned image, arguments, config, defaults
  launches/<name>.json                a launch frozen exactly as it was validated (one recipe each, until a lab run replaces it)
  recipes/<vendor>/<card>/<model>.<engine>.<context>k[.<n>x].json   (n = cards in the setup)
                                      one recipe (~400 bytes): weights, engine, settings, proof
  models/<id>.json                    a model: family, release date, what it is for (families.json: their order)
  builds/<org>/<repo>@<rev>.json      a build (pinned weights): format and size
lab/            run, check and publish recipes (lab.py try | convert | render | build | files | check); digest.py: the Monday report
dist/           catalog.json: everything above, rendered: each GPU setup's models best first, each with its default recipe, and at most 3 picks
site/           local.sybilsolutions.ai and its API (static, on Cloudflare Pages)
sdk/            js/ and python/: pick a recipe for a GPU, print the command
app/            local-ai: run a recipe on any Linux, from a terminal or a status bar
plugin/         what the Omarchy Local AI plugin reads (paths are fixed)
data/           everything the registry held before, as it was; nothing reads it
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

A configuration card is one model on one hardware setup (card count, machine
count, total memory). It opens on that model's default recipe there, the one
`lab/catalog.py` ranks first, and its picker lists every recipe best first,
marking the default, the fastest and the longest context. Each card shows
separate decode, prefill and context tiles, the selected recipe's evidence and
what it needs of the host (RAM, disk/NVMe, logical CPUs). Selecting a recipe
changes its decode, prefill, context, host requirements, evidence and command
together, and Command opens that exact command within the card with a copy
button and a link to the full recipe. A hardware page lists its models in the
catalog's order, the recommended one first.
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
`npm run build` fetches newly used cards; to refresh existing snapshots, run
`node scripts/model-cards.mjs --refresh` from `site/`, then build.
Hardware image provenance lives in `site/lib/hardware-photos.json`; add the
original-source image and its attribution there when adding hardware.

## Adding or updating a recipe

Recipes are never written by hand. Run one:

```bash
python3 lab/lab.py try <repo>@<commit> --model <id> --engine tabbyapi-exl3 --card <card> --set ctx=65536 --set draft=mtp
```

`try` rents the card on Vast (or RunPod, or `--on endpoint --endpoint <url>` for your own machine), runs the six checks, writes the recipe only if all pass, and destroys the machine. `lab/campaign.py <plan>` runs many at once. `lab.py convert <card>` re-runs a `legacy` recipe the same way.

A passing run writes the recipe, its run record in `lab/runs/` and the weights' build record, and prints the files to commit. Run `make check` and open a pull request with those files. Leave `dist/` and `plugin/` alone: they are built on main, so pull requests do not conflict in them. [CONTRIBUTING.md](CONTRIBUTING.md) has the steps, a model file to copy, and the fix for each message `lab.py check` prints.

### Bounties

Cards and models without a tested recipe carry a **$50 bounty**: [open bounties](https://github.com/sybil-solutions/local-ai-registry/issues?q=is%3Aissue+is%3Aopen+label%3Abounty).
Claim one with `/attempt`, run it with the [recipe kit](https://github.com/sybil-solutions/local-ai-recipe-kit), and open one PR with the recipe `lab.py try --on endpoint` wrote and the kit's submission file under [`data/sources/recipe-kit/<card id>/`](data/sources/recipe-kit/README.md).
The rules are in [BOUNTIES.md](https://github.com/sybil-solutions/.github/blob/main/BOUNTIES.md); every PR follows [CONTRIBUTING](https://github.com/sybil-solutions/.github/blob/main/CONTRIBUTING.md), and a recipe PR the steps in [CONTRIBUTING.md](CONTRIBUTING.md).

## Using it

- **Omarchy Local AI 6.10+** reads `plugin/v3/recipes.json`; older versions retain the independent v2 export and cache.
- **Anything else** reads `dist/catalog.json` (or https://local.sybilsolutions.ai/api/v2/catalog.json): `cards.<card>.picks` lists recipe keys for one card, first one recommended; `cards.<card>.models` lists the card's models best first, each with its `default` recipe, the `fastest`, the `longest` context and every recipe best first (`recipes`); `cards.<card>.setups` does the same for each setup (one card, several cards in one machine, several machines); and `recipes.<key>.launch` is the rendered launch. No recipe is left out for its model's age. The SDKs in `sdk/` do the matching for you (`pick` takes a `model` for that model's default).
