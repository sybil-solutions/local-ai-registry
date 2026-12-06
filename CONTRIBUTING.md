# Contributing a recipe

A recipe is what a passing lab run writes. Nobody writes one by hand, and nobody edits a proof.
The general rules for every repository are in the organisation's
[CONTRIBUTING](https://github.com/sybil-solutions/.github/blob/main/CONTRIBUTING.md); this page is the recipe path.

## The steps

1. **The model.** `registry/models/<id>.json` must exist. If it does not, write it (one file, [example below](#a-model-file)).
   A fine-tune, an abliterated or an uncensored build is its own model with its own id, never the base model's.
2. **The launch.** Either a template in `registry/engines/` with `--set`, or a frozen launch: copy the closest file in
   `registry/launches/`, name it for what you run, and change it to exactly that. A container image is pinned by
   digest and comes from a builder the registry admits (`lab/image_trust.py`). A pull request cannot admit its own
   builder: open an issue and ask.
3. **The run.** Rent the card, or start the server yourself and point the lab at it:

   ```bash
   # a rented card (Vast or RunPod); the machine is destroyed afterwards
   python3 lab/lab.py try <repo>@<commit> --model <id> --engine tabbyapi-exl3 --card <card> --set ctx=65536

   # your own machine: start the server exactly as the launch says, then
   python3 lab/lab.py try <repo>@<commit> --model <id> --engine <launch name> --card <card> \
       --on endpoint --endpoint http://127.0.0.1:<port> --gpu "<your GPU>"
   ```

   `try` says before the run what would get the pull request refused (an unknown model, a fine-tune under its
   base model, an image that is not admitted). All six gates must pass. Then it writes the recipe, the run record
   and the build, and prints the files to commit.
4. **Check.** `make check`.
5. **The pull request.** One recipe change per pull request, holding the files below and nothing else.

## What the pull request holds

`python3 lab/lab.py files <recipe.json>` prints the list for a recipe.

| File | Written by |
|---|---|
| `registry/recipes/<vendor>/<card>/<…>.json` | `lab.py try` |
| `lab/runs/<card>.<…>.json`, the run record | `lab.py try`. Commit it unchanged: the recipe's proof is its hash |
| `registry/builds/<org>/<repo>@<revision>.json`, the weights' format and size | `lab.py try`, or `lab.py build <recipe.json>` |
| `registry/launches/<name>.json` (and the script it starts) | you, when no template fits |
| `registry/models/<id>.json` | you, once per model |
| `registry/cards/<vendor>/<card>.json` | you, when the card is new |

Leave `dist/` and `plugin/` as they are on main. They are built from `registry/` after the merge, so two pull
requests never conflict in them. CI accepts them unchanged, or exactly as `make` writes them.

## A model file

`registry/models/qwen3.5-9b.json`:

```json
{
  "family": "qwen",
  "name": "Qwen3.5-9B",
  "released": "2026-02-26",
  "reasoning": true,
  "vision": true,
  "about": "Alibaba's 9B model from February 2026: small enough for an 8 GB card, with a 64K–128K window.",
  "good_for": "Fast answers and light agent work on 8–12 GB cards",
  "logo": "qwen",
  "hf": "Qwen/Qwen3.5-9B"
}
```

`family` is one of `registry/families.json`. `good_for`, `logo` and `hf` are optional.

## What `lab.py check` refuses, and the fix

| It says | Do this |
|---|---|
| its run record is not in lab/runs/ | `git add` the `lab/runs/` file `try` wrote. Nothing in `lab/runs/` is ignored any more except `failed/` |
| the proof has no run-record hash | The proof was written by hand. Run `lab.py try` |
| its run record is a run of engine … | The launch changed after the run. Run `lab.py try` again |
| its weights have no build record | `python3 lab/lab.py build <recipe.json>` |
| model … has no registry/models/….json | Write the model file |
| … is a fine-tune and … is the base model | Give the fine-tune its own model file and pass that id as `--model` |
| registry/models.json: models and builds are one file each now | `python3 lab/models.py` |
| dist/… is neither current nor as on main | `git checkout origin/main -- dist plugin` (`upstream/main` in a fork's clone) |

## A branch older than this layout

Models and builds were one file, `registry/models.json`, and pull requests carried `dist/` and `plugin/`.
After merging or rebasing on main:

```bash
git checkout origin/main -- dist plugin                          # the generated files are main's (upstream/main in a fork's clone)
git show <your branch>:registry/models.json > registry/models.json
python3 lab/models.py                                            # moves only what main lacks, then removes the file
python3 lab/lab.py build registry/recipes/<…>.json               # if check asks for the build
git add lab/runs/<your record>.json registry/models registry/builds
make check
```

## For maintainers

- **Generated files.** `.github/workflows/generate.yml` builds `dist/` and `plugin/` after each push to main and
  commits them. It pushes with a deploy key: the secret `GENERATE_DEPLOY_KEY`, a write deploy key that is on the
  bypass list of the ruleset on main. Without the secret the workflow only warns; run `make` and merge that.
- **Admitting an image builder** is a change to `BUILDERS` or `OFFICIAL` in `lab/image_trust.py`, made on its own
  after reading the builder's repository and workflow.
- **`registry/run-record-exempt.json` and `registry/kv-floor-exempt.json` are closed lists**: recipes accepted
  before a rule existed. Nothing is added to them.
- **One pin, several quants.** A build is keyed by `<repo>@<revision>`. When recipes of one pin take different
  files, the build names each quant and its size is the largest download.
