---
name: local-ai-recipe
description: Qualify, benchmark, replay, review or submit a Local AI registry recipe. Use for pinned inference launches, single-GPU or multi-GPU variants, six lab gates, C1/C2/C4/C8 sweeps, evidence validation and registry PR checks.
---

# Local AI recipe

Work from the root of a full `sybil-solutions/local-ai-registry` checkout. If this skill is installed elsewhere, clone the repository or use the user's registry fork. Read its `README.md`, `docs/sweeps.md` and `docs/releases.md` for the version in use. Use Python 3.12 and Node 22. Keep credentials, private hostnames, user prompts and raw engine logs out of the submission.

## Choose a candidate

1. Fetch the intended base and work on a clean branch. Preserve any unrelated local work. Check `registry/cards/<vendor>/`, `registry/models.json`, `registry/recipes/<vendor>/<card>/` and the rendered setups in `dist/catalog.json`.
2. Run `python3 lab/lab.py render "$EXISTING_RECIPE"` on the closest working example. Compare GPU model, memory, GPUs **per machine**, machines, context, sequences, host requirements, image digest, weight commit and mount layout.
3. Reuse an existing engine profile when it expresses the launch. For a distinct frozen launch, add a unique ID and matching filename under `registry/launches/`. Keep separate one-card and two-card recipes. Only use a variant suffix for meaningful differences within the same setup. Requalifying the same launch updates its existing recipe. Let the catalog group candidates and rank them. Inspect any change in first picks.
4. Pin the full image digest or allowed build commit and the full weight revision. Match tensor parallelism and per-machine card count. Check GPU visibility, sequence capacity, memory use, filesystem space and scratch requirements. Avoid changing shared defaults to make one candidate pass.

## Plan and run

Set `WEIGHTS` to `org/model@<40-hex-commit>`, `MODEL` to the registry model ID, `PROFILE` to the profile ID, `CARD` to the card ID, and `GPU` to the actual GPU name. Use identical `--set key=value` options in preview and execution, if any.

```sh
python3 lab/lab.py try "$WEIGHTS" --model "$MODEL" --engine "$PROFILE" --card "$CARD" --dry-run
```

Review the complete plan before starting anything. An unqualified live `try` defaults to a paid rental. Use an authorized owner endpoint unless a paid run is explicitly requested. For remote machines, follow the applicable fleet instructions. Preserve live workloads. Use a spare device if possible. Before an authorized maintenance window check active requests and recent traffic, retain the exact original service, arrange recovery on every exit and verify it after restoration.

Start the exact plan on an isolated port with the selected devices, pinned files mounted read-only and the specified resources. Inspect the running image, mounts, command and visible devices. Confirm the served ID and context at `/v1/models`. An endpoint name alone cannot prove hardware or launch identity. Set `ENDPOINT` to the origin, for example `http://127.0.0.1:18019`. If needed, provide `LAB_API_KEY` through the environment.

```sh
python3 lab/lab.py try "$WEIGHTS" --model "$MODEL" --engine "$PROFILE" --card "$CARD" \
  --on endpoint --endpoint "$ENDPOINT" --gpu "$GPU"
```

Use the printed successful attempt for `GATES` and the recipe path for `RECIPE`. Require all six gates and the correct served ID. Inspect the context input tokens, answer and speed accounting. Keep failed attempts local. Never substitute a different run, a proxy or a hand-written proof. Rerun after changing execution inputs.

## Measure and verify

Keep the same idle endpoint. Run once for each candidate and retain the path printed as `TRACE`.

```sh
python3 lab/sweep.py --recipe "$RECIPE" --endpoint "$ENDPOINT" --waves 3
```

Review the records for private data. Require a warm-up and three complete waves at every supported level up to eight. If the endpoint lacks token usage, report the limitation and keep the acceptance result separate. Never report skipped levels as zero. Distinguish total throughput from individual stream speed, and configured context from the retrieval prompt actually tested.

```sh
python3 lab/evidence.py --recipe "$RECIPE" --gates "$GATES" --sweep "$TRACE" --attach
python3 lab/evidence.py --recipe "$RECIPE"
make
git diff --stat
git status --short
```

Confirm the intended setup in `dist/catalog.json`, inspect the plugin exports and check the SDK's generated Docker GPU count. Newer resource requirements can exclude v2. Avoid changing the resource contract to force eligibility.

## Submit and verify

- Stage only the intended source, both evidence paths printed by the tool and the regenerated outputs. Review changes, commit locally, fetch the base again, and run `make check-submission BASE=origin/main` on the committed tree. For a fork, use the actual upstream base. Image trust reads committed Git blobs. Resolve failures at their source.
- On an authorized submission open a PR with topology, immutable pins, six-gate results, tested context, C1 acceptance, sweep medians, limitations and changes to recommendations. Link the evidence files. Follow the active environment's PR tools, required checks and review rules. A passing local build is only the first check.
- When rollout is authorized, verify the merged commit, deployment and `make check-live`. Confirm the release ID in each app after refreshing. Check the original model endpoint with a real request and report which service remains running. Never clear a user's model directory or local edits to repair a refresh.
