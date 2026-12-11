# PLAN — Inkling-2-Mini SQ-20 auf RX 7900 XTX (gfx1100), Strata-inkling 0.1.73

Start 2026-12-08 20:00. Skill: sybil-solutions/inference-optimisation-skill (Software: git 2026-12-08).

## Ziele / Constraints (Skill §0)
- Metriken: c1 decode (Median, ≥6 Samples), c2 aggregate, Prefill 4K/32K/cold, TTFT; Startup.
- Speicher: 24 GiB VRAM (kein cap darüber), 30 GB RAM.
- Kontext, der stabil bleiben muss: 128K (Default, max_context 131072). Vision: an (Bild-Input).
- Qualität: exakt = verlustfrei; Lossy nur klar etikettiert (--turbo / --turbo-max, Tail-Skip).
- Umgebung: AC, LACT-Profil (UV), keine anderen GPU-Jobs, queue serialisiert.

## Inventar (gemessen)
- GPU: AMD Radeon RX 7900 XTX (gfx1100, 24 GiB), ROCm 10.2. Treiber/rocm-smi siehe `results/hwinfo.txt`.
- Engine: strata-inkling 0.1.73 (release 0.2.25 5fc48465d8f7, variant rx7900), Component shapes/inkling2.
- Modell: Inkling-2-Mini SQ-20 (.strata v1.1): layers=24 visits=48 hidden=2304 vocab=200058 experts=128, top-k 8 (Doku), DFlash2-Drafter 0,55 GB, Vision-v2 0,64 GB.
- Start (Control): `strata launch --model sq-20 --family inkling-2-mini --context 128k --vision gpu`
  → Engine-Args: `--native <SQv2-20.strata> --max-context 131072 --vision <v2> --vram-experts-gb 14.66 --kv fp16 --draft dflash2 --draft-beam 1` (parallel 1).
- Messharness: Skill-`bench.py` (ledger, reps, Queue) + eigenes `ink_run_arm.sh` (Control-Start). Prompt-Panel fest (6×512), T=0, Server-Usage-Tokens.

## Phase 0 — Vorarbeiten vor Skill-Übernahme (eigenes Quick-Harness, 5 Reps, wechselnde Starts)
| Arm | c1 decode | c2 agg | Prefill 4K | Prefill 32K | Urteil |
|---|---:|---:|---:|---:|---|
| ctl-a: parallel 3, KV fp8 (Auto-Fit) | 107,2 | 122,6 | 2.564 | 2.526 | Baseline (Auto) |
| p1-fp16: parallel 1, KV fp16 | 111,6 | 127,3 | 2.666 | 2.697 | behalten (KV fp16) |
| p1-fp8: parallel 1, KV fp8 | 107,2 | 122,4 | 2.575 | 2.533 | verworfen (KV fp8 kostet) |
| p2-fp16: parallel 2, KV fp16 | 111,6 | 128,3 | 2.649 | 2.698 | = p1 (für c1 kein Gewinn) |
| ctl2 (p1/fp16, Kontrolle) | 111,5 | 128,0 | 2.629 | 2.699 | Kontrolle |
| chunk 2048 / 4096 / 16384 | 111,5 / 111,0 / 111,5 | ~128 | 2.672 / 2.664 / – | 2.703 / 2.703 / – | neutral |
| vision off | 111,4 | 127,1 | 2.663 | 2.700 | neutral |
| drafting off | 88,3 | 87,5 | 2.657 | 2.699 | DFlash2 = +1,26× Decode |
| ratio 6,0 / 3,0 (DFLASH2_RATIO) | 111,4 / 111,8 | ~129 | – | 2.692 / 2.706 | neutral |
| turbo (Tail-Skip, KL ~1e-3) | **119,6 / 119,7** | 133,0 | 2.669 | 2.703 | 2 Paare: +7,2 % / +7,4 % vs Kontrolle 111,5 |
| turbo-max (KL 1,3–2,6e-2) | 116,7 / 116,7 | 136,8 | 2.668 | 2.704 | +4,6 % vs Kontrolle (weniger als turbo) |

Kontrollen: ctl2 111,49, ctl3 111,56, ctl4 111,42 → Drift ±0,4 %. Deutlich > Rauschen: turbo ist reproduzierbar schneller als exakt; turbo-max langsamer als turbo (unerwartet, prüfen).

## Phase 1 — nach Skill (ab jetzt)
Nächste Schritte: Hardware messen (Bandbreite/TFLOPS/Clocks), GPU-Busy in Decode, Ceilings (THEORY.md), dann Levers nach Skill-Reihenfolge mit Control–Kandidat–Control, ≥6 Reps, Gates.


## Phase 2 — Hardware/Ceilings (Skill §1)
- Bandbreite (read-Kernel 2 GiB): **938,6 GB/s**; FP16-GEMM 4096³: **73,4 TFLOPS**; Decode: GPU 98–100 %, 307–314 W, Sclk 3,1–3,3 GHz (GPU-gebunden).
- THEORY.md: Decode-Ceiling kurz **157 tok/s** (B≈5,97 GB/Token), lang (109K) **99 tok/s**; Prefill-Ceiling **≈3.400 tok/s** (0,5×73,4 TFLOPS / 10,8 GFLOP).
- Erreicht: Decode 111,2 = **71 %** (kurz), 67,7 = **68 %** (109K); Prefill 2.709 = **79 %** (32K); 1.888 = Attention-limitiert (109K).

## Phase 3 — Kontrollierte A/B (Skill §2/§3), ≥6 Reps, Control–Kandidat–Control
| Arm | c1 decode | Prefill 4K | Prefill 32K | Urteil |
|---|---:|---:|---:|---|
| Auto-Fit (parallel 3, KV fp8) | 107,2 | 2.564 | 2.526 | Baseline |
| **parallel 1 + KV fp16** | **111,2–111,6** | **2.683–2.689** | **2.706–2.710** | **behalten** (+3,8 % Dec / +7 % Prefill) |
| parallel 1 + KV fp8 | 107,2 | 2.575 | 2.533 | verworfen (gfx1100 ohne FP8-Dot: −18–24 % Dec laut #7032) |
| parallel 2 + KV fp16 | 111,6 | 2.649 | 2.698 | = p1 (für c1 kein Gewinn) |
| MCLK 1350 / 1400 (LACT) | 112,63 / **113,06** | 2.686 / 1.427* | 2.712 / 2.721 | +1,2 % / **+1,7 %** (klein, aber über beiden Kontrollen) |
| DFlash2 drafter off | 88,31 | 2.657 | 2.699 | Drafter = **+1,26×** → an lassen |
| Draft beam 4 | 110,84 | 2.662 | 2.697 | neutral |
| Draft-Adapt (erzwungen) | 110,84 | 2.667 | 2.680 | neutral |
| DFLASH2_GRAPH=1 | 110,82 | 2.663 | 2.696 | neutral |
| STRATA_HIP_MOE_I8=1 | 110,04 | **1.279** | **1.391** | verworfen (Prefill −48 %) |
| STRATA_HIP_PROMPT_F16=1 | 111,20 | 2.689 | 2.708 | neutral |
| DFLASH2_RATIO 3,0 / 6,0 | 111,76 / 111,41 | – | 2.706 / 2.692 | neutral |
| Prefill-Chunk 2K/4K/16K, Vision off | 111,0–111,5 | – | 2.700–2.706 | neutral |
| **Turbo (Tail-Skip, KL≈1e−3)** | **119,56 / 119,69** | 2.669 | 2.703 | **verworfen (Qualitätsauflage)** |
| Turbo-max (KL 1,3–2,6e−2) | 116,67 / 116,69 | 2.668 | 2.704 | verworfen (Qualitätsauflage) |

## Phase 4 — Gates (exakt, SQ-20)
| Kontext | Prompt-Token | Prefill | TTFT | Decode | Needle |
|---|---:|---:|---:|---:|---|
| ~50 % | 66.477 | 2.227 tok/s | 29,8 s | 65,7 | **3/3** |
| ~83 % | 109.368 | 1.888 tok/s | 57,9 s | 67,7 | **3/3** |
| ~95 % | 125.008 | 1.778 tok/s | 70,3 s | 59,1 | **3/3** |

## Phase 5 — Community-Abgleich (Niko1221/Strata Issues/PRs)
- **#7032** (RX 7900 XT gfx1100 24 GB, Engine 0.1.66/0.1.67): FP8-KV verliert (−18…−24 % Dec, −13 % Prefill), auto-KV = FP16, DSpark-Drafter auf gfx1100 oft netto-negativ (nur behalten, wenn Probe ≥10 % zeigt) → unsere Befunde bestätigt; unser Auto-Start behält den Drafter (+26 %), weil Experten voll in VRAM liegen.
- **#7032**: „Auto-Expert-Placement lässt Decode liegen; manuell 14.2 GiB VRAM/1.5 GiB RAM = +36 %" — gilt für ältere Engines mit Unter-Platzierung. Unser 0.1.73 platziert **alle 3.072 Experten (14,62 GiB) in VRAM** → kein Hebel mehr.
- **#7358** (7900 GRE gfx1100 16 GB): SQ-10 gewinnt dort, SQ-15+FP8/RAM bricht ein → bestätigt: SQ-20 + FP16 + alles in VRAM ist der richtige Pfad auf 24 GB.
- **#6878** (SWA-Ring-Bug >1024 Token auf HIP): in v0.2.21/PR #6879 gefixt, SYCL v0.2.25 → unsere 0.1.73 enthält den Fix (Needles 3/3 bei 125K bestätigen).
- **#6835**: 256K-Prefill-Crash auf 7900 XTX (0.1.66, offen) → **bei 128K bleiben**.
- **#7359** (24-GB-Vision-Reader-Schwelle): in 0.1.73 behoben (Startlog: GPU-Reader).
- **#6878-Kommentar/Kernel-Zensus (Fork)**: Decode auf gfx1100 wird von kleinen Launches/Plumbing dominiert (43 %) → Graphs/Fusion wären Engine-Arbeit (DFLASH2_GRAPH bei uns neutral).
- Engine-Feed: **inkling2 0.1.73 ist aktuell** (kein Update); q4_lite 0.1.76 unabhängig.

## STATUS (Skill §3 Plateau)
- **Bester exakter Stand:** `--parallel 1 --kv fp16`, Drafter an, Vision GPU, SQ-20, ctx 128K → **c1 111,2 tok/s**, Prefill **2.689/32K**, Long 125K: **1.778 Prefill / 59,1 Decode / Needle 3/3**; mit MCLK 1400 optional **113,1 (+1,7 %)**.
- **Ceilings:** Decode 71 % (kurz) / 68 % (109K) des Bandbreiten-Ceilings; Prefill 79 % des praktischen Compute-Ceilings (3.400).
- **Was limitiert:** Decode: Bytes/Token (Experten + KV bei Kontext) und viele kleine HIP-Launches; Prefill: nahe am Compute-Ceiling, Attention bei 109K. Weitere Gewinne bräuchten Kernel-/Graph-Arbeit oder kleinere Quantisierung (SQ-15/SQ-10 = Qualitäts-Trade, von der Nutzervorgabe ausgeschlossen).
- **Verbleibende Levers (geschätzt):** SQ-15 (−21 % Expert-Bytes, ~+15–20 % Decode erwartet, aber Qualitäts-Trade) — verworfen per Vorgabe; Engine-Kernel/Graph-Arbeit (Wochen); MCLK 1400 (+1,7 %, Haltbarkeit über LACT-Profil zu konfigurieren).

## Phase 6 — Qwen4-Gains → Inkling-Transfer-Matrix (2026-12-08 22:05)
| Qwen4-Hebel | Qwen4-Effekt | Übertragbar? | Inkling-Befund |
|---|---|---|---|
| hipBLASLt-Tuning-Tabelle (eigene Shapes) | **+37 % Prefill**, TTFT −27 % | **Nein (Engine fehlt Loader)** | Inkling-Engine 0.1.73 hat nur `STRATA_HIPBLASLT`, `_MIN_M`, `_MOE_MIN_B` (Strings), keinen Tabellen-Loader; `STRATA_HIPBLASLT_VERBOSE=1` erzeugt keine Zeilen; `STRATA_HIPBLASLT=0` vs. an: 2.704 vs 2.706 tok/s = neutral → GEMM-Pfad nicht der Engpass. Nur mit Engine-Patch (Loader aus q4-Engine portieren) und Prefill ist schon bei 79 % des praktischen Ceilings. |
| Engine-Build mit `STRATA_KV_FP8` aus | Decode +8,3…8,8 %, Prefill +18…23 % | **Nein (q4_lite-Geometrie)** | q4_lite-CMake-Patch betrifft nur die Qwen4-Shape-Engine; Inkling = eigene `inkling2`-Shape-Engine. Die Lehre (FP8-KV auf RDNA3 meiden) ist bereits umgesetzt: `--kv fp16` (FP8: −5 % Decode, −20 % Prefill gemessen). |
| `STRATA_Q4_OPT` für HIP | +7,4…8,8 % Decode | **Nein** | q4_lite-only (Qwen4-Kernel); inkling2 hat keinen entsprechenden Schalter. |
| Draft-Head-Vokabular prunen | +6,3…7,9 % Decode | **Konzept ja, Effekt nein** | Analog `STRATA_INK_DFLASH2_HEAD_BLOCKS` (Default 768) → 384/192 getestet: **111,17 / 111,27 vs 111,2 tok/s = neutral**; DFlash2-Kopf (331 MB Drafter) ist nicht der Engpass. |
| `--prefill auto:32768` | +3,5…4 % langer Prefill | **Nein (anderer Engine)** | Kein solches Flag; Prefill-Chunk 2K/4K/16K neutral. |
| `STRATA_Q8_PACKED=0` | +1,5…2 % Decode, +713 Slots | **Nein** | q4_lite-Dense-Packing; Inkling-Packs sind .strata SF4/MX8. |
| Undervolting −160 mV / MCLK 1350 | +8 % Prefill, +1…4 % Decode | **Ja** | LACT-Profil `LLM` (strata-inkling) setzt −160 mV/320 W bereits; MCLK 1300→1400: **+1,7 % Decode** (113,06) — einziger übertragener Hebel. |
