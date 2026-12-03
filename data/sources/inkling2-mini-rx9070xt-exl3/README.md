# Inkling 2 Mini on one RX 9070 XT 16 GB (ExLlamaV3 + TabbyAPI, EXL3 3.6 bpw + MTP/DSpark, vision, 128K)

Owner runs on Parth Thakre's machine, 2026-12-03.

| | |
|---|---|
| Card | AMD Radeon RX 9070 XT 16 GB (gfx1201, Navi 48), with nothing else on it: the desktop ran on the CPU's iGPU |
| Host | Ryzen 7 9700X, 32 GB DDR5, Fedora 45, kernel 7.3.6, system ROCm 7.2 packages (to build) |
| Engine | [parth-thakre/exl3-rdna4-recipe@b6f0904](https://github.com/parth-thakre/exl3-rdna4-recipe/tree/b6f09045512b5f03724d613d08bf17ef8e15f1a4): ExLlamaV3 b053208 (v1.6.9 plus one commit) with the recipe's RDNA4 patch, TabbyAPI 4d49d47 unpatched, PyTorch 2.13 + ROCm 7.2 wheels |
| Weights | `turboderp/Inkling-2-Mini-exl3@91947fc` (branch `sc_3.60bpw`): all 19 files checked against the Hub (`evidence/weights-sha256.txt`) |
| Launch | `registry/launches/exllamav3-rdna4-inkling-2-mini-exl3-sc3.6bpw-mtp-vision-128k-rx-9070-xt-16gb.json` (host program, `serve/run_tabby_inkling.sh`) |

The profile (`serve/config.inkling.yml` in the recipe): the model's own MTP head as a DSpark block drafter (2 tokens),
vision with the tower in system RAM, 8-bit keys and values, a 131,072-token cache with requests up to 130,816 tokens,
one request at a time, prefill chunks of 1,024 tokens.

## Install

One clean install of the recipe at b6f0904, following its README: `setup/fetch_deps.sh`, `setup/make_venv.sh`,
`setup/build_exllamav3.sh` (clones b053208, applies the patch, compiles for gfx1201), `setup/install_tabby.sh`,
`setup/download_models.sh inkling`. Before it starts the server, `tools/run-exl3.sh` checked the build and wrote
`build.txt`: the recipe checkout at the commit the launch pins with no changes to tracked files; `exllamav3/` at
`EXLLAMAV3_COMMIT` with the recipe's patch applied (the patch reverses cleanly and the changed files are the patch's)
and a built extension; `tabbyAPI/` at `TABBY_COMMIT` with no changes, and its `config.yml` the one the recipe's
installer wrote. Every run's `build.txt` shows the same build and the same extension (sha256 `9ad493114495ae3f`).

Review then tightened the runner, after these runs (`tools/` isn't part of the launch hash, so the proofs stand): it
now also compares the patched files' contents with the pinned commit plus the patch, checks that the extension the
recipe's venv imports is the one in `exllamav3/` and was built after those files, reads the pins with the caller's
environment cleared, refuses `CTX`, `VENV`, `PYTHONPATH`, `EXL3_*`, `EXLLAMAV3_*` and `TABBY_*` (TabbyAPI also reads
settings from `TABBY_<SECTION>_<FIELD>`), always runs the long check, and holds the new proof aside until every check
has passed. `evidence/build-check.txt` is the tightened check run on the same install afterwards: it passes.

Upstream v1.6.9 on ROCm can't load the MTP head's dense MLP (`BC_GatedMLP: guh/gu must be contiguous`); the patch's
32-row GatedMLP buffers are what make it load.

## Lab runs

Each run is `tools/run-exl3.sh`. It starts `serve/run_tabby_inkling.sh` from the install, runs `lab.py try
… --on endpoint` with the server's API key (`LAB_API_KEY`), sends two test images (`tools/vision/`), then runs
`tools/extra-checks.py`: a coding prompt, the 1920x1080 test card once at temperature 0, and a prompt of about 124k
tokens (sized with the server's tokenizer) with a fresh random 5-digit code at the end, at TabbyAPI's default
temperature (the request sets none). It samples the server's own VRAM
from amdgpu fdinfo once a second (`tools/procvram.sh`) and the machine with `tools/memwatch-amd.sh`. A run passes when
all of that passes; only then does it leave its proof in the recipe.

All five runs passed all six lab gates, recalled `58213` from the 91,890-token context gate, recalled their own code
from the long prompt, and read the 1920x1080 card right at temperature 0 (the 640x360 card was only sent at 0.6,
and was right in every run).

| run (UTC) | decode (story) | prefill (lab / server) | long prompt (server) | code prompt | server VRAM, loaded / peak | card peak | MemAvailable fall | images at 0.6 |
|---|---|---|---|---|---|---|---|---|
| **20261203T091646** | **45.0** | **1,621 / 1,764** | **124,000 tok, 1,669 tok/s** | **66.6 tok/s** | **15,204 / 16,187 MiB** | **16,246 MiB** | **5.52 GB** | **both right** |
| 20261203T092045 | 48.3 | 1,699 / 1,765 | 123,902 tok, 1,664 tok/s | 66.6 tok/s | 15,204 / 16,187 MiB | 16,244 MiB | 5.33 GB | both right |
| 20261203T092728 | 54.1 | 1,671 / 1,765 | 123,817 tok, 1,665 tok/s | 68.6 tok/s | 15,203 / 16,187 MiB | 16,233 MiB | 5.97 GB | 1080p read `47229` |
| 20261203T093136 | 46.0 | 1,629 / 1,765 | 124,000 tok, 1,668 tok/s | 66.4 tok/s | 15,203 / 16,151 MiB | 16,244 MiB | 5.34 GB | 1080p read `47229` |
| 20261203T093517 | 43.4 | 1,705 / 1,767 | 124,000 tok, 1,670 tok/s | 66.3 tok/s | 15,177 / 16,189 MiB | 16,233 MiB | 5.24 GB | both right |

- **The proof** (bold) is the median by decode of the runs that passed every check (093517, 091646, 092045: 43.4, 45.0, 48.3 tok/s). The
  rule was set before the runs. The two runs with an image miss failed, and the runner put the previous recipe back.
  Every run has its `lab.py` run record: the proof's is in `data/lab-runs/`, all of them in
  `evidence/lab-runs/<run>/run-record.json`. Each passing run added its proof to the recipe file in turn; the
  committed recipe is what `lab.py` writes for the proof run alone (its run record's proof, with the log hash of that
  record), with the other runs' entries dropped.
- **Decode on the story prompt moves with the drafter.** The speed gate's story is sampled at temperature 0.8, and
  TabbyAPI logged 28-72% of drafted tokens accepted across these runs (`server.log`, request #8); the 54.1 run is the
  72% one. On the coding prompt (an LRU cache module with tests, 2,000 tokens at temperature 0.6) acceptance was 71-75%
  and decode 66.3-68.6 tok/s.
- **The 1920x1080 test card.** Every run read the 640x360 card right and named the red circle and blue square on both.
  At temperature 0.6 the larger card's `4729` sometimes comes back as `47229`: it was right in 7 of the 10 runs at
  b6f0904 (these five and the five below). At temperature 0 all 10 read it right. Earlier, on the d3f839a install,
  twelve requests to one server got it right 8 times, against 5 of 12 with the attention code from before review's
  fixes (`evidence/image-sampling.txt`), so the misreads aren't from those fixes. The llama.cpp recipe (#611) read it
  right in all 12 of its runs at 0.6.
- Prefill (lab) is `lab.py`'s figure for the whole context request, answer included; server is TabbyAPI's own count for
  the 91,890-token prompt.
- VRAM: "loaded" is the server's own figure when the first request arrives. The peak comes during the 91,890-token
  context gate, where PyTorch also logged all 11 of each run's failed allocations (`HIPCachingAllocator … OOM`) and
  carried on; every request completed. The ~124k-token prompt that follows peaked at about 15,890 MiB. With the card
  at 16,233-16,246 of 16,304 MiB, nothing else fits on it.
- MemAvailable fall is the first sample (before the server starts) minus the lowest, in decimal GB (`memwatch.csv` keeps
  the recipe kit's kB / 10^6). The vision tower lives in system RAM. `needs.host_ram_gb` is 7, the largest fall in
  any run at b6f0904 (6.11 GB, below) rounded up; `disk_gb` is the 19 files (12.68 GB).
- TabbyAPI's `log_auth_keys: false` (in the recipe's config) keeps the API keys out of `server.log`.

### Earlier runs

- `evidence/earlier-runs-b6f0904/`: five runs of the same build, before the launch's `setup` text changed (it named a
  RAM figure that one of them, 090335, went past). Same checks; all five passed the gates, the long prompt and the
  temperature-0 image; 085616 misread the 1080p card at 0.6.

  | run (UTC) | decode | prefill (lab / server) | long prompt | code | loaded / peak | MemAvailable fall |
  |---|---|---|---|---|---|---|
  | 20261203T085616 | 48.0 | 1,644 / 1,778 | 124,114 tok, 1,675 tok/s | 65.1 | 15,203 / 16,187 MiB | 5.48 GB |
  | 20261203T085959 | 46.6 | 1,626 / 1,766 | 124,000 tok, 1,671 tok/s | 65.5 | 15,177 / 16,187 MiB | 5.50 GB |
  | 20261203T090335 | 45.6 | 1,584 / 1,764 | 123,902 tok, 1,668 tok/s | 66.4 | 15,204 / 16,147 MiB | 6.11 GB |
  | 20261203T090712 | 44.9 | 1,692 / 1,767 | 123,902 tok, 1,668 tok/s | 66.6 | 15,203 / 16,147 MiB | 4.99 GB |
  | 20261203T091129 | 50.0 | 1,632 / 1,764 | 123,902 tok, 1,670 tok/s | 67.8 | 15,178 / 16,187 MiB | 5.89 GB |

- Five runs before those, from the recipe's previous commit d3f839a (the same patch file as b6f0904) on an install
  whose exllamav3 tree had been brought to the fixed patch by hand rather than rebuilt, also passed the gates; four
  misread the 1080p card at 0.6. Their logs aren't kept here: no number in the launch or recipe comes from them, and
  `evidence/image-sampling.txt` keeps the image sample from that install.

## Files

- `evidence/lab-runs/<run>/`: `lab-try.log`, `run-record.json`, `build.txt`, `server.log` (TabbyAPI), `memwatch.csv`,
  `server-vram.csv`, `vision-check.json`, `extra-checks.json`, `peak.txt`, and the machine before the start
  (`free-before.txt`, `rocm-smi-before.txt`). The proof run also has `rendered-launch.json`.
- `evidence/image-sampling.txt`: counts of the answers to the 24 requests behind the image note.
- `evidence/build-check.txt`: the tightened build checks, run on the install after the runs.
- `evidence/weights-sha256.txt`: sizes and sha256 (git oid for small files) of all 19 weight files, next to the Hub's.
- `evidence/probe.json`: the recipe kit's `tools/probe.py`.
- `tools/run-exl3.sh`, `tools/extra-checks.py`, `tools/memwatch-amd.sh`, `tools/procvram.sh`, `tools/vision/`: the run,
  the extra checks, the samplers, and the test images with their generator and checker. `RECIPE_DIR` points at the
  recipe install; `DEV` selects the card's sysfs directory on another machine (default `card1`).
