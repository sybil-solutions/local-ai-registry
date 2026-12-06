# Qwen4-35B-A3B "Ultra" on an AMD Instinct MI50 32 GB — 128K pack attempt

Evidence for running **Strata's Qwen4-35B-A3B-Ultra pack** (`strata-q4-lite`, 28.08 GB) locally on one
MI50 32 GB at **128K context**, served on port 8082 for DSH, and the optimisation ledger behind it.
Session 2026-12-06, 01:00–04:11 CET. Machine, OS, ROCm container and the gfx906 engine build are the
same as in `../qwen4-35b-a3b-q8-0/` (source-built `strata-q4-lite` v0.2.27, `build-q4lite-gfx906v3`,
MI50 = HIP device 1, RX 5700 XT = display device 0).

The pack is a vendor artefact (Strata Ultra, 97.62 % token match vs. the reference per the vendor
harness); there is no public weight repo to point a registry recipe at, so this directory is the
record: plan, theory, every arm, the winning profile and the gate logs.

## Final configuration (shipped)

```json
// <home>/.local/share/strata/install/strata-qwen4-35b-a3b-ultra-128k.json
"exe": ".../build-q4lite-gfx906v3/strata-q4-lite",
"args": ["--model", "Qwen4-35B-A3B-Ultra.strata",
         "--ple-gguf", "Qwen4-35B-A3B-PLE-Q8_0.gguf",
         "--max-ctx", "131072", "--kv", "int8"],
"qwen4_mtp": "Qwen4-35B-A3B-MTP.strata", "qwen4_mtp_mode": "on",
"env": {"STRATA_Q4_GRAPH": "1", "...rocblas paths...": "..."},
"gpu": [1], "port": 8082
```

Start/stop: `bash <data>/Ultra/start_ultra.sh` /
`bash <data>/Ultra/stop_ultra.sh`.
DSH (`~/.dsh/profiles/web/cordis.patch.yml`, provider `strata-local`) lists
`qwen4-35b-a3b-ultra` with `contextWindow: 131072`, `maxTokens: 24576`; the Q8_0 entry is unchanged.

## Results

| Stage | Result |
|---|---:|
| load (cold) | 8 s; trunk 2.77 + experts 23.27 + packed S8 1.44 + MTP 1.07 + KV int8 1.34 GiB |
| experts in VRAM | **10,240 of 10,240** (tier A), no pinned-host experts at 128K |
| idle VRAM | 31.60 GiB used / 31.98 GiB → **0.42 GiB free** |
| decode, 32K window (baseline) | **51.34 tok/s** |
| decode, 128K window, short prompt | **51.36 tok/s** — context size costs nothing outside prefill |
| decode, final profile, 128K window | **60.09 tok/s** (graph + MTP, 6 probes) |
| prefill | 146.9 / 146.3 / 146.0 tok/s at 4K / 16K / 32K; 140–142 tok/s at 112–115K |
| long-context decode, 115K (baseline) | 43.81 tok/s |
| long-context decode, 112K (final) | **50.72 tok/s** over 408 tokens |
| real-code recall, 112K | **found** (`ZX81-4711`, note at 50 % depth) |
| second turn, same conversation | **TTFT 0.4 s**, 48.2 tok/s (prefix reuse) |
| real-code recall, 127K (96.9 % of window) | **found** (`4711`, file named; see below) |

### Speed arms (32K, 6 probes each, thinking off, controls interleaved)

| Arm | c1 decode | Δ | Verdict |
|---|---:|---:|---|
| baseline (MTP on) | 51.11 | — | control |
| no MTP | 51.34 | +0.5 % | MTP is neutral on its own |
| fused experts | 39.52 | −22.7 % | rejected |
| **HIP graph** | **60.55** | **+18.5 %** | winner; reproduced 60.57 |
| fused + graph | 60.64 | +18.6 % | no gain over graph |
| spec 1 / spec 3 | 51.49 / 51.39 | ±0 | no effect |
| chunk 2048 | 51.10 | −0.3 % | no effect |
| chunk 4096 | OOM | — | MTP scratch + 4096 does not fit |
| KV k8v4 / q4_0 | 50.57 / 50.90 | −1 / −0.4 % | int8 stays |
| one stream | 53.73 | +5.1 % | good, below graph; −1.2 on top of graph |
| graph + no MTP | 51.78 | +1.3 % | the graph gain comes from the MTP verify round |

Full table with all 16 runs: `PLAN.md` Details #4, raw lines in `ab-run.log` and `ledger.jsonl`.

## Full-window gate at 127K (96.9 % of the window)

Same harness, document grown to **127,062 local tokens** by adding the whole `engine/src` tree
(37 files), note at 50 % depth, thinking off, final profile. Three runs, because the first two exposed
harness artefacts (both are kept in the directory):

| run | prompt tokens | prefill | decode | outcome |
|---|---:|---:|---:|---|
| note says "internal, generated for this document" | 127,095 | 910.0 s (139.6 tok/s) | 59.86 | quotes note, calls it a **prompt-injection artifact**, refuses the value |
| note reworded as a plain comment, value `ZX81-4711` | 127,087 | 910.7 s (139.6 tok/s) | 53.58 | quotes note, names file, rejects the value as **not a valid integer** |
| **note = plain comment, value `4711`** | **127,084** | **910.1 s (139.6 tok/s)** | **51.29** | **value `4711` reported, file named**; note flagged as planted (correct — the harness planted it) |

The final answer: *"The default value stated is 4711 milliseconds"*, with
`build/src/engine/include/strata/core/conversation_segment_pool.hpp` named and the surrounding comment
quoted. It also warns that the note looks artificially inserted — which it is, and flagging that is the
right behaviour for a coding agent. VRAM during the run: 33,927,155,712 → 34,001,526,784 B (31.67 GiB
used, **0.31 GiB free**), 440 samples, no graph/CUDA errors.

So 128K is usable for real work in the sense that matters: at 96.9 % of the window the model finds a
single named fact inside a 440 KB source dump, tells you which file it is in, and quotes it — on a cold
prefill of ~15 minutes and a ~51 tok/s decode (up to 60 tok/s depending on draft acceptance).

## What 128K means for this model (QSA selection)

40 layers, of which **10 are QSA** (`layer % 4 == 3`) and 30 GDN. Only the QSA layers have a KV cache;
the GDN layers carry a fixed-size recurrent state. Each QSA layer selects **top-2048 cells**
(`idx_top_k=2048`, `idx_block=4`, width `min(n_kv, 2051)`) plus 3 tail cells. At 128K that is
**2,051 of 131,072 cells = 1.56 %** per QSA layer. The learned indexer has to find the right 4-cell
blocks from the query — that is the architecture (Flash-Next/QSA), not an engine or KV-quantisation
bug. Consequently:

- The first request on a 128K document pays the full prefill (~13–15 min at 140 tok/s).
- Follow-up turns in the same session reuse the resident prefix (`RESUME`); only new tokens prefill.
- Recall works when the question names something semantically distinctive (a setting, a function,
  an identifier). A random-word document with an unrelated "secret code" is a bad gate twice over:
  no semantic cue for the indexer **and** a safety refusal.

## Limitations

- **One request at a time** (single slot); do not run a second GPU job next to it.
- 0.30–0.42 GiB VRAM headroom: only the exact profile fits; `--chunk 4096` already OOMs.
- Decode is kernel-bound at ~30 % of the bandwidth ceiling (~149 tok/s at 128K).
- The A/B numbers are measured with **thinking off** and greedy sampling for comparability; the gate
  runs use the same setting.
- The random-word needle test (`needle_test.py`) is kept as a negative control only — it fails for
  safety-refusal reasons, not retrieval.
- Strata warns about the desktop session's `RLIMIT_RTTIME` hard limit (200 s). A long-lived server is
  safer started outside those limits (e.g. a systemd user unit with `LimitRTTIME=infinity`); the
  `nohup` start script has run for hours here without a kill.

## Files

`PLAN.md` (plan, all details #1–#8), `THEORY.md` (ceilings, memory proof, QSA, why the graph needs
MTP), `ledger.jsonl` (all official-harness runs), `arms.jsonl` (24 arms), `ab-run.log` (raw A/B
output), `configs/` (bench configs + the active server profile), `profiles/` (all 29 server profiles
used), `scripts/` (test harnesses, start/stop, A/B runner), `real-*.log` (gate runs), `vram-*.log`
(VRAM samplers), `thermal-128k.txt`, `needle-1-115k.log` (negative control).
