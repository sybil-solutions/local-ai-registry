# Inkling 2 Mini SQ-10 on one RTX 3060 12 GB — native Strata engine

Owner-machine evidence for `registry/recipes/nvidia/rtx-3060-12gb/inkling-2-mini.strata-inkling.128k.json`
(launch `strata-inkling-2-mini-sq-10-k8v4-128k-rtx-3060-12gb@f1ec56dca751`, weights
`strata-engine/Inkling-2-Mini-Strata@04996a1e2c45009b6a04f2af126cb6bdb2ba3587`) on `registry/cards/nvidia/rtx-3060-12gb.json`.

One continuous session on one machine (`2026-12-05 02:34–02:38 UTC`): `lab/lab.py try --on endpoint` passing all six gates at 128K (`131,072` tokens) with 1 Hz VRAM and host-memory telemetry (`memwatch.jsonl`) across the entire run, followed by an image check in the same serving session (`vision-check.json`).

## Machine

- **GPU:** NVIDIA GeForce RTX 3060 12 GB (Ampere, `sm_86`, stock 170 W power limit, driver `615.78.08`, CUDA UMD `13.4`)
- **CPU / RAM:** AMD Ryzen 7 5800 (8 cores / 16 threads), 31.2 GiB system RAM (`26.9 GiB` / `27,589.2 MiB` `MemAvailable` before start)
- **OS:** Omarchy Linux, kernel `7.2.15-1-omarchy`
- Desktop compositor (Hyprland + quickshell) used `404 MiB` VRAM before start; no other model server was running. Details in `host.json`, `meminfo.txt`, and `nvidia-smi-before.txt` / `nvidia-smi-after.txt`.

## Engine and weights

Strata native host stack (no container):

| Artifact | Release / Revision | SHA-256 |
|---|---|---|
| `strata-inkling-0.1.73-linux-x86_64-cuda-cuda13.tar.gz` | `Niko1221/Strata` `v0.2.25` | `80ada2c5b61606b2e2d655181b4eabada15b63e38989e840ecd59ba26a1107f4` |
| `strata-control-0.1.74.4-linux-x86_64.tar.gz` | `Niko1221/Strata` `v0.2.27` | `688077849b461c09fa8b0518ea5f19de28457af5a11cb88fc64f418411988cb7` |
| `Inkling-2-Mini-SQ-10.strata` (10.47 GB) | `strata-engine/Inkling-2-Mini-Strata@04996a1e` | `ac4d452ad03e4930abd9d46f9c5eec22b2f75a1da45a1e49bd24ccd58b065934` |
| `Inkling-2-Mini-Vision.strata` (636 MB) | `strata-engine/Inkling-2-Mini-Strata@04996a1e` | `6589eff47f9c20bc3a032faa3d449f10bf4f04a84cc6b2ee8a44d51d2b6fc677` |
| `tokenizer.json` (26.2 MB) | `strata-engine/Inkling-2-Mini-Strata@04996a1e` | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |
| `chat_template.jinja` | `strata-engine/Inkling-2-Mini-Strata@04996a1e` | `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc` |

## Serving shape

- **Context & KV:** `131,072` tokens, 1 slot, `--kv k8v4`. All `3,072` routed experts load in VRAM (`trunk=1.87 GB`, `0` host experts at start). Strata's elastic expert pool keeps K/V on the GPU (growing from `8,192` to `98,304` tokens via virtual memory during the 91,890-token context gate with no copy, temporarily moving `461` cold experts to the pinned `2.41 GiB` host arena while keeping `2,611` on the card, then restoring `3,040` on the card when the long request ends). Full `131,072`-token occupancy was not exercised; the context gate reached `91,890` prompt tokens (`98,304` peak allocated KV, 70.1% of 128K), and minimum free VRAM during the session was `109 MiB` (observed at `02:35:20Z` during early KV growth from `16,384` to `24,576` tokens, before elastic expert shedding restored headroom alongside the `404 MiB` desktop compositor).
- **Host RAM & disk:** Measured `MemAvailable` drop was `6,770.1 MiB` (`6.61 GiB`), recorded as `needs.host_ram_gb: 8` and `needs.disk_gb: 11.134` for the pinned weights. Strata Control also passes `--conversation-cache-gb 8` (`$HOME/.local/state/strata/conversations/Inkling-2-Mini-SQ-10.strata`), which wrote `1,188 MiB` during the 91.9K context gate (up to `8 GiB` cap). Note: `needs` and `setup` metadata in the launch JSON were clarified after the `2026-12-05` proof without changing the pinned runtime, weights, command, or launcher script (`@f1ec56dca751` and `launch_config_sha256` `8c9094ed...` remain identical to the run; the recorded proof's original `launch_sha256` `4351ce93...` is preserved untouched).
- **Vision:** `--vision Inkling-2-Mini-Vision.strata`. Strata runs the vision reader on CPU on cards under 24 GB (`0 MiB` VRAM overhead).
- **Drafting & fidelity:** `--draft off` (exact answers, no tail skip, no output or reasoning caps). On a 12 GB card, Strata's DFlash 2 drafter reserves 1,255 MiB and spills 505 experts off VRAM; leaving drafting off keeps all 3,072 experts on the GPU at load.

## Results

`lab/lab.py try --on endpoint` passed all **6/6 gates** (`log` prefix `sha256:be7a7fe72283d435`):

| Gate / Check | Result |
|---|---|
| `load` | `/v1/models` lists `inkling-2-mini-sq-10` (`context_length: 131072`, `input_modalities: ["text", "image"]`) |
| `chat` | `"red, yellow, blue"`, `finish_reason: "stop"` |
| `reasoning` | Train problem -> **`130`** with `326` chars of separated `reasoning_content` (no `<think>` in `content`) |
| `tools` | Called `get_weather({"city": "Paris"})`, returned `"Paris is currently 17°C and overcast. Code: 2add3f39"` (`calls_again: 0`, `415` thinking chars) |
| `context` | Exact vault code **`58213`** recalled from **`91,890`** cold unique prompt tokens (70.1% of 128K) in `146.2 s` (**`629 tok/s`** cold prefill) |
| `speed` | **`41.6 tok/s`** (`994` tokens in `23.9 s` streamed window / `25.4 s` total, `"counted": "tokenizer"` via `/v1/messages/count_tokens`) |
| Vision check (outside gates) | 64×64 solid red PNG -> `"red"` (`finish_reason: "stop"`, `2.21 s`, CPU picture reader) |

### Telemetry (`memwatch.jsonl`, 193 samples at 1 Hz)

- **VRAM:** `404 MiB` before start -> **`11,832 MiB` peak** (`109 MiB` session minimum free out of `12,288 MiB`, observed at `02:35:20Z` during the early `16,384 -> 24,576` KV growth pressure event; the long-context gate reached `91,890` prompt tokens / `98,304` peak allocated KV, and full 131K occupancy was not exercised)
- **System RAM:** `27,589.2 MiB` idle -> `20,819.1 MiB` minimum (`6.61 GiB` maximum `MemAvailable` drop)
- **Swap:** **`0.0 MiB`** used throughout
- **GPU thermal / power:** `50–67 °C`, `21.1–170.0 W`

## Files

| File | Role | SHA-256 |
|---|---|---|
| `../../../lab/runs/rtx-3060-12gb.inkling-2-mini.strata-inkling-2-mini-sq-10-k8v4-128k-rtx-3060-12gb.128k.20261205T023801.json` | Untouched `lab/lab.py try` record (`log` prefix `be7a7fe72283d435`) | `24887cf3f7245647242457e54267345f9115bfc89c05b87b51180ab6f89a71ba` |
| `lab-try.log` | Console output of `lab/lab.py try --on endpoint` | `b76d71b1f8bea356225b440f1fbf9bd6c069d072bcd69a4b8ef727ab7e07b42e` |
| `run-server.log` | Sanitized `strata-inkling` engine log for the gate session | `e9091f27b8e114f4dbfd6d112f2812ce2f5be5b9f34d45a639dbbab683947107` |
| `memwatch.jsonl` | 1 Hz `nvidia-smi` + `/proc/meminfo` log across the run (193 samples; ends `02:38:03Z` mid-vision check) | `9864598d080dd7dba645fe5bdaadba6d95351f05841e38aa8c98d4ede29adf32` |
| `host.json` | Machine, OS, driver, and Strata version facts | `1716727f7aee6e8e18b1a716f1871409da413b5994813a8c1eb0bc14f6f823e5` |
| `meminfo.txt` | `/proc/meminfo` snapshot before server start | `c08cf9d84112013cb72d0413b1704ea16305dd5c052e93c0437820e7be15ca23` |
| `nvidia-smi-before.txt` | `nvidia-smi` snapshot before server start | `585221f94de724e879278aa16225c6da0fa3763d62091b372f7203f267df0b2c` |
| `nvidia-smi-after.txt` | `nvidia-smi` snapshot captured at `20:38:03` (100% GPU, 147 W) during the 2.21 s vision check immediately after the 6 gates ended at `20:38:01` | `44de5bc3ef5419be0fff4c7bf667300cce51e827471ef7483873841d67a017e1` |
| `vision-check.json` | Verified real image round-trip in the same serving session | `c7f6c9ca433551ff7936bf7c6ce978cd7a8299c2bce27f6b294e5b3620c819f1` |
