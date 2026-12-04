# Inkling 2 Mini on one RX 9070 XT 16 GB (ExLlamaV3 + TabbyAPI, EXL3 3.6 bpw + DFlash2, vision, 128K)

Owner runs on Parth Thakre's machine, 2026-12-04.

| | |
|---|---|
| Card | AMD Radeon RX 9070 XT 16 GB (gfx1201, Navi 48), with nothing else on it: the desktop ran on the CPU's iGPU |
| Host | Ryzen 7 9700X, 32 GB DDR5, Fedora 45, kernel 7.3.6, system ROCm 7.2 packages (to build) |
| Engine | [parth-thakre/exl3-rdna4-recipes@c292877](https://github.com/parth-thakre/exl3-rdna4-recipes/tree/c292877889a8f6b6f66d9d7ef9515921a8dd25e8): ExLlamaV3 b053208 (v1.6.9 plus one commit) with the recipe's RDNA4 patch, TabbyAPI 4d49d47 unpatched, PyTorch 2.13 + ROCm 7.2 wheels |
| Weights | `turboderp/Inkling-2-Mini-exl3@91947fc` (branch `sc_3.60bpw`), all 19 files checked against the Hub (`evidence/weights-sha256.txt`); drafter `parth-thakre/Inkling-2-Mini-DFlash2-EXL3-8.0bpw@b98b081`, all 6 files checked (`evidence/drafter-sha256.txt`) |
| Launch | `registry/launches/exllamav3-rdna4-inkling-2-mini-exl3-sc3.6bpw-dflash2-vision-128k-rx-9070-xt-16gb.json` (host program, `serve/run_tabby_inkling.sh`) |

The profile (`serve/config.inkling.yml` in the recipe): inco.ai's DFlash2 drafter for Inkling 2 Mini
([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), Apache-2.0) as EXL3 8.0 bpw,
7 draft tokens with at most 16 rows per decoding step (`draft_max_rows`), vision with the tower in system RAM, 4-bit keys
and values, a 131,072-token cache shared by up to 3 requests (one request can use 130,816), prefill chunks of 1,024.

## Why this profile

Upstream ExLlamaV3 refuses the DFlash2 drafter on Inkling (`DFlash2 target_layer_ids contains a layer outside the target
model`, filed as [turboderp-org/exllamav3#657](https://github.com/turboderp-org/exllamav3/issues/657)): its taps count
executions of Inkling's looped layers, its anchor and mask tokens need Inkling's embedding norm, and its selector softcaps
after the correction. The recipe's patch `0016` handles all three. The drafter itself is an EXL3 quant of inco.ai's
checkpoint (`setup/requant_draft.sh inkling` in the recipe; a second conversion gave the same bytes).

Greedy speed through TabbyAPI on the same install, the same session and the same prompts (six coding prompts, each
generating 1,000 tokens, one after another, then three at once, twice; `TEMP=0`; wall-clock output throughput), all on
this profile's 4-bit cache and `max_batch_size: 3`, against the model's own MTP head, which ExLlamaV3 runs as a DSpark
block drafter:

| drafter | one request at a time | three at once, combined | server VRAM loaded |
|---|---|---|---|
| MTP/DSpark head, 2 tokens (this PR's first drafter setting) | 64.8 tok/s | 122.6 / 123.4 | 14,549 MiB |
| MTP/DSpark head, 3 tokens, `draft_max_rows: 16` | 66.2 | 135.4 / 134.6 | 14,551 |
| MTP/DSpark head, 4 tokens, `draft_max_rows: 16` | 68.4 | 134.7 / 135.7 | 14,553 |
| MTP/DSpark head, 5 tokens, `draft_max_rows: 16` | 71.7 | 135.3 / 135.7 | 14,555 |
| MTP/DSpark head, 7 tokens, `draft_max_rows: 16` | 64.3 | 134.5 / 134.7 | 14,557 |
| **DFlash2 8.0 bpw, 7 tokens, `draft_max_rows: 16`** | **82.6** | **167.9 / 168.4** | 14,881 |

Greedy removes sampling noise, but each drafter leads Inkling to slightly different text (batched verification rounds
differently), so gaps of a few tok/s aren't resolved. Script `tools/conc.py` (`seq 6`, `code 3`); each config's TabbyAPI
file and log are in `evidence/drafter-sweep/` (the server was started with the config through the recipe's
`serve/run_tabby.sh --config`).

## Install

One install of the recipe at c292877 following its README: `setup/fetch_deps.sh`, `setup/make_venv.sh`,
`setup/build_exllamav3.sh` (here with `RESET=1`: it reset `exllamav3/` to b053208, applied the patch afresh and compiled
for gfx1201 from scratch), `setup/install_tabby.sh`, `setup/download_models.sh inkling` (the model and the drafter).
Before it starts the server, `tools/run-exl3.sh` checks the build and writes `build.txt`:

- the recipe checkout is at the commit the launch pins, with no changes to tracked files;
- `exllamav3/` is at `EXLLAMAV3_COMMIT` (read with the caller's environment cleared) with exactly the recipe's patch:
  the changed files are the patch's, and their contents equal that commit plus the patch;
- the extension the recipe's venv imports is the one in `exllamav3/`, built after those files were last written;
- `tabbyAPI/` is at `TABBY_COMMIT` with no changes, and its `config.yml` is the one the recipe's installer wrote;
- none of `CTX`, `VENV`, `PYTHONPATH`, `PYTORCH_*_ALLOC_CONF`, `LONG_*`, `EXL3_*`, `EXLLAMAV3_*` or `TABBY_*` is set.
  Since review it also refuses `BATCH`, `DRAFT` and `INKLING_CONFIG`, which `serve/run_tabby_inkling.sh` reads, and
  `PYTORCH_NO_*_MEMORY_CACHING`. These runs predate that. Each `server.log` shows TabbyAPI loading
  `serve/config.inkling.yml` itself (not a copy the launcher writes for those overrides), the DFlash2 drafter and
  `max_seq_len` 130,816, and PyTorch's caching allocator at work (its `HIPCachingAllocator … OOM` warnings). `tools/` isn't part of the
  launch hash, so the proof stands.

A first attempt stopped at the third check (the patch's new Python files were newer than an extension built before
them), which is why the extension was rebuilt. Every run's `build.txt` shows the same build; the extension's sha256,
`9ad493114495ae3f`, is the same as the earlier profile's build, since `0016` is Python only.

## Lab runs

Each run is `tools/run-exl3.sh`. It starts `serve/run_tabby_inkling.sh` from the install, runs `lab.py try
… --on endpoint` with the server's API key (`LAB_API_KEY`), sends two test images (`tools/vision/`) at temperature
0.6, then runs `tools/extra-checks.py`: a coding prompt (2,000 tokens at 0.6), the 1920x1080 test card at temperature 0,
and a prompt of about 124k tokens (sized with the server's tokenizer) with a fresh random 5-digit code at the end. It
samples the server's own VRAM from amdgpu fdinfo once a second (`tools/procvram.sh`) and the machine with
`tools/memwatch-amd.sh`. A run passes when all of that passes; only then does it leave its proof in the recipe.

All five runs passed all six lab gates, recalled `58213` from the 91,890-token context gate, recalled their own code
from the long prompt, and read the 1920x1080 card right at temperature 0.

| run (UTC) | decode (story) | prefill (lab / server) | long prompt (server) | code prompt | server VRAM, loaded / peak | card peak | MemAvailable fall | images at 0.6 |
|---|---|---|---|---|---|---|---|---|
| **20261204T082006** | **45.5** | **1,699 / 1,772** | **124,114 tok, 1,676 tok/s** | **87.5 tok/s** | **14,881 / 16,197 MiB** | **16,273 MiB** | **6.34 GB** | **both right** |
| 20261204T082400 | 43.2 | 1,708 / 1,770 | 123,817 tok, 1,661 tok/s | 79.1 tok/s | 14,881 / 16,197 MiB | 16,273 MiB | 6.18 GB | both right |
| 20261204T082744 | 43.4 | 1,702 / 1,772 | 124,114 tok, 1,675 tok/s | 83.5 tok/s | 14,881 / 16,197 MiB | 16,273 MiB | 5.73 GB | 1080p read `47229` |
| 20261204T083142 | 46.6 | 1,665 / 1,771 | 123,902 tok, 1,672 tok/s | 81.6 tok/s | 14,881 / 16,197 MiB | 16,273 MiB | 6.24 GB | both right |
| 20261204T083554 | 57.1 | 1,689 / 1,772 | 123,902 tok, 1,666 tok/s | 80.6 tok/s | 14,881 / 16,197 MiB | 16,273 MiB | 6.27 GB | both right |

- **The proof** (bold) is the median by decode of the runs that passed every check, the same rule as this PR's earlier
  runs. Four passed (43.2, 45.5, 46.6, 57.1 tok/s); with an even count it is the lower of the middle two, 45.5. The
  run with the image miss failed, and the runner put the previous recipe back. Every run has its `lab.py` run record:
  the proof's is in `data/lab-runs/`, all of them in `evidence/lab-runs/<run>/run-record.json`. The committed recipe
  is what `lab.py` writes for the proof run alone (its run record's proof, with the log hash of that record).
- **Decode on the story prompt moves with the drafter.** The speed gate's story is sampled at temperature 0.8, and
  TabbyAPI logged 16-39% of drafted tokens accepted on it across these runs (request #8 in `server.log`; 30% in the proof
  run, and the 57.1 run is the 39% one), against 28-72% with the MTP head's 2 tokens earlier. So on the gate's prose
  the decode figure is about the same as the first version's (45.5 vs 45.0 tok/s for the proofs). On the coding prompt
  it decoded at 79.1-87.5 tok/s with 44-50% accepted, against 65.1-68.6 tok/s with the MTP head in this PR's earlier
  ten runs. The drafter proposes 7 tokens a step, so a lower acceptance rate still commits more tokens per step than
  the head's 2.
- **The 1920x1080 test card.** Every run read the 640x360 card right and named the red circle and blue square on both.
  At temperature 0.6 the larger card's `4729` sometimes comes back as `47229` (4 of 5 right here; 7 of 10 with the MTP
  head earlier). At temperature 0 all five read it right.
- Prefill (lab) is `lab.py`'s figure for the whole context request, answer included; server is TabbyAPI's own count for
  the 91,890-token prompt.
- VRAM: "loaded" is the server's own figure once the model and drafter are up. The peak comes during the 91,890-token
  context gate, where PyTorch also logged six failed allocations (`HIPCachingAllocator … OOM`) per run and carried on;
  every request completed. With the card at 16,273 of 16,304 MiB, nothing else fits on it.
- MemAvailable fall is the first sample (before the server starts) minus the lowest, in decimal GB (`memwatch.csv`
  keeps the recipe kit's kB / 10^6). The vision tower lives in system RAM. `needs.host_ram_gb` stays 7: the
  largest fall in these runs, 6.34 GB, rounded up. Its low came during the 124,114-token extra check, after the gates;
  every request in a run is sent one at a time. With up to three requests in flight the recipe's notes recorded
  6.9-7.3 GB (MTP head, `max_batch_size: 3`), and its README says to plan on 8 GB of free RAM. `disk_gb` is the
  model's 19 files (12.677 GB) plus the drafter's 6 (0.601 GB).
- TabbyAPI's `log_auth_keys: false` (in the recipe's config) keeps the API keys out of `server.log`.

### Earlier profile

This PR first proposed the model's MTP head with 2 draft tokens, an 8-bit cache and one request at a time (recipe
b6f0904; ten runs, all passed the gates; proof 45.0 tok/s decode, 1,621 prefill, coding prompt 66.6 tok/s, server
15,204 / 16,187 MiB). Those runs, their logs and the README that described them are in this PR's history at
`220370dc`. The recipe still offers that head as `DRAFT=mtp`, about 330 MiB smaller; for sharing the card with a
light desktop at 128k its notes use `DRAFT=mtp BATCH=1 serve/run_tabby_inkling.sh`.

## Files

- `evidence/lab-runs/<run>/`: `lab-try.log`, `run-record.json`, `build.txt`, `server.log` (TabbyAPI), `memwatch.csv`,
  `server-vram.csv`, `vision-check.json`, `extra-checks.json`, `peak.txt`, `runner.out`, and the machine before the
  start (`free-before.txt`, `rocm-smi-before.txt`). The proof run also has `rendered-launch.json`.
- `evidence/weights-sha256.txt`, `evidence/drafter-sha256.txt`: sizes and hashes of the model's and the drafter's files,
  next to the Hub's.
- `evidence/drafter-sweep/<config>/`: the TabbyAPI config, `conc.py` output and loaded VRAM behind the drafter table.
- `evidence/probe.json`: the recipe kit's `tools/probe.py`.
- `tools/run-exl3.sh`, `tools/extra-checks.py`, `tools/conc.py`, `tools/memwatch-amd.sh`, `tools/procvram.sh`,
  `tools/vision/`: the run, the extra checks, the greedy speed script, the samplers, and the test images with their
  generator and checker. `RECIPE_DIR` points at the recipe install; `DEV` selects the card's sysfs directory (these
  runs used `DEV=/sys/class/drm/card0/device`; the default is `card1`).
