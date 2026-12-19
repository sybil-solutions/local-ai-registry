# Building and serving a registry release

A release is a set of files that can be copied to another machine. It contains
the catalog, hardware records and the v2 and v3 plugin exports. Images, model
weights and the historical data used to produce them stay outside the archive.

## Run from a clone

Use Node 22.18 or later in the Node 22 series. From the repository root, run

```sh
make serve
```

The read-only server verifies the files and holds one release in memory until
you restart it. It listens on 127.0.0.1:8787 and requires no npm install.
From another terminal, try

```sh
curl -fsS http://127.0.0.1:8787/api/v2/release.json
curl -fsS 'http://127.0.0.1:8787/api/v2/pick?gpu=RTX%203090&vram=24'
```

For just the server and its inputs, a sparse clone is sufficient.

```sh
git clone --filter=blob:none --sparse https://github.com/sybil-solutions/local-ai-registry.git
cd local-ai-registry
git sparse-checkout set dist plugin/v2 plugin/v3 sdk/js site/scripts site/functions
make serve
```

Point the desktop server's `LOCAL_AI_REGISTRY` or either SDK's `catalog(url)`
at the release URL. Old clients can still use the adjacent `catalog.json`.
The server also provides `hardware.json`, `plugin/v2/recipes.json`,
`plugin/v3/recipes.json`, `cards-index.json` and `gpus/<card>.json` under
`/api/v2/`. Picks on a multi-card-only device have `recipe: null`.
Use `node --experimental-strip-types site/scripts/serve.mjs --port 8800`
to change the port. The optional `--host` exposes the same public, unauthenticated
read API on the named interface. The full website has its own build below.

## Rebuild or review a change

Use a full checkout, Python 3.12, Git, Bash, jq, make and Node 22. No GPU,
registry credentials or remote inference calls are needed for the local gates.

```sh
make
make bundle
make -C app check
python3 lab/changes.py --base origin/main
cd site
npm ci --ignore-scripts --no-audit --no-fund
npm run build
```

- `make` regenerates the data and writes the manifest last. Review the diff
  and commit the source and generated outputs together. The age filter uses
  `age_as_of` in `registry/models.json`. Advance that date deliberately and
  review any removals or changes to the first pick in each setup.
- `make check` verifies every generated file against source, runs the lab
  tests and exercises both SDKs against a temporary local server. It never
  rewrites stale generated files. `make bundle` runs those checks before
  writing `dist/registry.tar.gz` and `dist/local-ai-server.zip` with fixed
  member names, modes and timestamps. The ZIP includes the standalone API,
  the two SDKs and the same release files. CI starts it in an empty directory
  and exercises the card and recommendation endpoints for every GPU.
- The site exports the verified bytes, generates GPU files and checks
  the exported HTML and the real pick handler against the catalog. The build
  reads checked-in model cards. Use `npm run refresh:cards -- --refresh` in
  `site/` to deliberately refresh their source data in a separate change.

`dist/release.json` lists the byte length and SHA-256 of each installed
file. The release ID hashes its body without `id`, serialized with recursively
sorted keys, compact separators and ASCII fields. The catalog's older
`sha256` hashes its canonical body. Always compare response bytes against
the **file** hash in the manifest, before reformatting or parsing the JSON.
The same content and policy have the same ID across commits.

## CI and distribution

The required `verify` job waits for registry checks, the rendered change and
image review, the Linux client and the site export. Any failure or skipped
dependency fails the gate. The change summary lists added and removed counts
and first-pick changes. A shared profile edit also changes its rendered recipes.
Historical evidence stays in source. Changes claiming a new lab pass must
match the complete rendered launch and meet the lab's speed floor.

After a successful main push, the release job uploads the server ZIP, data
archive and manifest as one Actions artifact named with the commit and attempt.
Open [CI](https://github.com/sybil-solutions/local-ai-registry/actions/workflows/ci.yml),
select a successful main run for the commit you want, and download its
`registry-<commit>-<attempt>` artifact. Extract the outer Actions wrapper
into an empty directory. The canonical repository attests all three files.
Use the GitHub CLI in that directory to verify their origin before running
or unpacking them. Set `COMMIT` to the full SHA of the selected run.

```sh
repo=sybil-solutions/local-ai-registry
for file in local-ai-server.zip registry.tar.gz release.json; do
  gh attestation verify "$file" --repo "$repo" --signer-workflow "$repo/.github/workflows/ci.yml" \
    --source-digest "${COMMIT:?}" || exit 1
done
unzip local-ai-server.zip
cmp release.json local-ai-server/dist/release.json && (cd local-ai-server && node server.mjs)
```

The [standalone guide](standalone.md) includes examples for both bundled
clients. To use the smaller data archive with an existing checkout, run

```sh
mkdir snapshot
tar -xzf registry.tar.gz -C snapshot
cmp release.json snapshot/release.json
```

From the matching source checkout, run
`node --experimental-strip-types site/scripts/serve.mjs --bundle /absolute/path/to/snapshot`.
On startup the server verifies the complete set of files. A manifest hash
detects mixed or damaged files. Clients still trust the source of the manifest.
For long-term replay, keep a verified archive and its corresponding commit.
The URLs at `main` and on the public website can change.

## Rollout and recovery

1. Publish the registry first. Check that the release and catalog are available
   together under `main/dist/` on raw GitHub. Existing catalog URLs stay valid.
2. Deploy the site and its Pages Functions from that same revision. For
   Cloudflare Pages use `site` as the root, Node 22, `npm run build` as the
   build command and `out` as the output directory. Include `site/functions`
   for the dynamic pick endpoint. The build must have access to `dist`,
   `plugin` and `sdk/js` in the parent checkout.
3. Use `python3 lab/check_live.py --site https://your-preview.example` for a
   full website preview. Run `make check-live` on the deployed commit to
   compare the public files, HTML, every GPU entry and its dynamic pick to that
   checkout and to raw GitHub. The separate Live registry workflow retries
   while caches converge. It checks an independent deployment and does not
   publish to Pages.
4. Once both surfaces agree, release the SDKs and desktop app that default
   to the manifest. A failed refresh preserves the desktop's last good copy.
   A new install needs a reachable first release.

If the live check fails, compare the expected ID to both served manifests
and inspect the Pages build for the exact commit. Redeploy that revision
when the build or rollout was missed. For a bad data change, revert the
source change through review, regenerate all outputs together and run the
same checks before rolling out again. A self-hosted server can restart with
its previous verified bundle. Never splice files from two releases.

### Direct uploads to Cloudflare Pages

For a project configured for Direct Upload, a GitHub merge leaves the previous
Pages deployment active until an authorized publisher uploads the new export.
Use a clean checkout of the merged commit, an authenticated Wrangler CLI, and
the project name in `PAGES_PROJECT`. The commands below assume the production
branch is `main`. Keep the site's `functions/` directory beside `out/` so
the deployment includes the live pick handler.

```sh
set -eu
git fetch origin main
commit=$(git rev-parse HEAD)
test "$commit" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
make bundle
(cd site && npm ci --ignore-scripts --no-audit --no-fund && npm run build)
git diff --exit-code HEAD
(cd site && wrangler pages deploy out --project-name="${PAGES_PROJECT:?}" \
  --branch="verify-$commit" --commit-hash="$commit" --commit-dirty=false)
```

Set `PREVIEW` to the immutable URL printed by Wrangler. Check the preview and
make sure the branch has not advanced before publishing the same files.

```sh
set -eu
python3 lab/check_live.py --all-cards --site "${PREVIEW:?}"
git fetch origin main
test "$commit" = "$(git rev-parse HEAD)"
test "$commit" = "$(git rev-parse origin/main)"
git diff --exit-code HEAD
(cd site && npm run check:export && wrangler pages deploy out --project-name="${PAGES_PROJECT:?}" \
  --branch=main --commit-hash="$commit" --commit-dirty=false)
make check-live
```

For a fork, use `lab/check_live.py --site` and `--raw` with that fork's
own site and raw mirror. The default `make check-live` targets the upstream
registry. Keep the last working Pages deployment ID until all checks pass.
