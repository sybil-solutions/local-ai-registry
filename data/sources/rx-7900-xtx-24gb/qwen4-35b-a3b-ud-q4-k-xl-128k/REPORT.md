# Qwen4-35B-A3B UD-Q4_K_XL @ 128K auf RX 7900 XTX — Hill-Climb-Report

Stand: 2026-12-07 · Skill: `inference-optimisation` (Hill-Climb, Ceilings zuerst, paarweise Controls, Gates).
Stack: Strata (q4_lite-Geometrie, **eigener Quell-Build 0.1.75.2**), RX 7900 XTX 24 GB, Ryzen 9 7900X, 30 GB RAM, NVMe.
Kontextfenster: **131.072 Token (128K), int8-KV**, `parallel 1` (ein reservierter Slot).

## 1. Ergebnis

| Metrik | Baseline (Q4_K_XL, offizieller Build 0.1.73, Stock-Spannung) | **Jetzt** | Ceiling (geschätzt) | Wie gemessen |
|---|---:|---:|---:|---|
| **c1 Decode** | **131,5 tok/s** (Median aus 10 Läufen) | **157,0 tok/s** (Median aus 14 Läufen) → **+19,4 %** | ~250–310 (theoretisch), realistisch 150–180 | `bench.py`: 6 Prompts × 512 Token, T=0, Server-Usage-Tokens, Median je Lauf |
| c1 Decode, bestes kaltes Panel | – | **159,4 tok/s** (8 Samples: 145–182) | – | dito, 8 Wiederholungen |
| c1 Decode, Dauerlast (25-min-Soak) | – | **153,8–161,5 tok/s** (5 Iterationen) | – | 5× (Panel + 125K-Needle + 111K-Needle + Deutsch-Panel), keine Fehler, Junction 62–87 °C |
| **Gate 30 s uncapped** | **126,4 tok/s** (3.801 Token) | **144,6 tok/s** (4.096 Token) → +14,4 % | – | ein Essay-Request, Thinking an, Token aus Usage |
| **Prefill 32K** (21.543 T) | **3.558–3.635 tok/s** | **4.778 tok/s** (frischer Server) / **5.316–5.331** (warmer Server) | ~4.500–5.000 | kalter, eindeutiger Prompt, `prompt_tokens ÷ TTFT` |
| **Prefill 79K** (78.879 T) | 3.789 tok/s | **5.078 tok/s** | ~4.500–5.000 | dito |
| **Prefill 111K** (111.289 T) | 3.624 tok/s | **5.200 tok/s** (+43 %) | ~4.500–5.000 | dito |
| **Prefill 126K** (125.687 T) | – | **5.226 tok/s**, TTFT **24,0 s** | – | dito |
| Needle 50 / 85 / 96 % des 128K-Fensters | – | **3/3, 3/3, 3/3 exakt** (65.539 / 111.289 / 125.687 T) | – | 3 Codes in ~50/85/96 % Dokument, exakte Antwort |
| Prompt-Cache Folge-Turn (8.907 T) | – | **TTFT 2,93 s kalt → 0,18 s warm → 0,03 s** | – | 2. Turn derselben Konversation |
| Deutsch-Panel (3 Prompts) | – | **156,5–160,5 tok/s** (4 Messreihen) | – | `german_bench.py`, 3×512, T=0 |
| Tools / Reasoning / Chat | – | PASS (Tool-Roundtrip zitiert Code, 17×23=391, deutsch) | – | `gate.py basic` |
| VRAM / RAM Peak | 25,28 / 25,75 GB · ~27 GB | **~25,5 / 25,75 GB · 27,8 GB** | 25,75 GB | rocm-smi + `free`-Sampler |
| Thermik unter Dauerlast | – | 310 W, Junction 86–87 °C | – | rocm-smi im Soak |

**Community-Einordnung:** Für UD-Q4_K_XL auf 24-GB-RDNA3 sind die besten öffentlichen Werte
**116,3 tok/s @3K / 112,2 @61K** (Strata #8330, Windows/32 GB) bzw. 117–124 tok/s (Q4_K_M, #8010).
Mit **157 tok/s @128K** liegt dieser Stand ~**+35 %** über dem besten öffentlichen Q4_K_XL-Wert.
Die offizielle Engine 0.1.75.1 desselben Modells erreichte hier 118,7 tok/s / 4.490 Prefill —
unser Build ist **+33 % Decode** und **+18 % Prefill** schneller.

## 2. Was die Gains brachte

| Hebel | Gemessener Effekt | Evidenz |
|---|---|---|
| **Eigener Engine-Build 0.1.75.2** (Quelle main @209be8e) mit **`STRATA_KV_FP8` aus** | Decode **+8,3…8,8 %** (3/3 Paare), Prefill **+18…23 %** gegenüber dem 0.1.73-Build | KV_FP8 kostet laut Issue #8089 12–30 % Decode auf RDNA3; Build ohne die Macro, Prefill-Kernel von 0.1.75.1 |
| **`STRATA_Q4_OPT` für HIP freigeschaltet** (Qwen4-Speedups, nur CUDA-Builds hatten sie) | **+7,4…8,8 % Decode** (3 Paare +/−; `STRATA_Q4_OPT=0` als A/B: 0,926) | portiert aus alesha-pro/Strata qwen4-opt (RTX 3090: 165,6→181,4 tok/s); setzt u. a. `STRATA_QFUSE=1` (eigener A/B: QFUSE=0 kostet 2 %) |
| **Draft-Head-Vokabular prunen** (`--mtp-draft-vocab …_latin_de.bin`, 62.363 statt 248.320 Zeilen) | **+6,3…7,9 % Decode** (5 Paare); Prefill neutral | Kopf 540 MB → 99,9 MiB, wird 4×/Verify-Schritt gelesen (~1,76 GB/Schritt weniger); Akzeptanz 74,7 → 70,2 % |
| **GPU-Undervolting −160 mV** + MCLK 1350 (LACT-Profil) | **+8,0 % Prefill**, Decode +0,7…3,8 % | 2 Paare; früherer 12-min-Soak: −160 mV stabil, −200 mV crasht, −180 mV ohne Mehrgewinn |
| **`--prefill auto:32768`** | +3,5…4 % Prefill bei 79K | 2 Paare (davor/danach) |
| **`STRATA_Q8_PACKED=0`** | +1,5…2 % Decode; +713 Expert-Slots (7.637→8.350), Trefferrate 98→99 % | 3 Paare |
| **Summe** | **+19,4 % Decode**, **+32…34 % Prefill 32K**, **+43 % Prefill 111K**, TTFT@126K −19 % | s. o. |

Der zentrale Fund war zweistufig: (1) der **MTP-Draft-Kopf** (540 MB, 4× pro Schritt) war der
größte Einzelposten im Decode — Vokabular-Pruning nach dem Skill-Lever „prune the draft LM head“;
(2) die **offizielle q4_lite-Engine ist auf RDNA3 absichtlich/versehentlich ausgebremst**
(KV_FP8-Macro für alle Nicht-Default-Geometrien + Qwen4-Speedups nur für CUDA) — ein eigener
Quell-Build mit zwei kleinen CMake-Patches holt beides zurück.

## 3. Was weitere Gains begrenzt

- **Decode ist GEMV-/Kernel-gebunden**, nicht Bandbreiten-gebunden: gemessene Bandbreite 721,8 GB/s
  (HIP-Copy), ~7,7 GB Bytes pro Verify-Schritt (dense ~2,0 + Experten-Union ~2,5 + Kopf 0,4 + Draft 4×0,71)
  ⇒ naives Ceiling ~250–310 tok/s bei ~3,5 akzeptierten Token/Schritt. Erreicht: 157 ⇒ **~50 %**,
  d. h. die kleinen GEMV-Kernel holen ~50 % der Peak-Bandbreite. Rest = Kernel-Arbeit (MoE-GEMV,
  Verify-Window, QSA-Attention), nicht Konfiguration.
- **Prefill ist am praktischen Ceiling:** 5,2K tok/s @111–126K bei ~25–29 TFLOPS effektiv
  (Peak ~122 TFLOPS). 5.200 von ~5.000 geschätzt zeigt: die Schätzung war zu konservativ;
  mehr als ~5,5K sind mit dieser Karte/Quant kaum zu erwarten.
- **Sporadische TTM-Evictions:** bei 98–99 % VRAM-Belegung verschiebt der Treiber gelegentlich
  GPU-Speicher („graphics driver paused … Linux moved memory"), einzelne Requests verlieren 5–20 %.
  `--vram-reserve-mib 768`, `STRATA_RESIDENT_HEADROOM_GIB=4`, `--kv-grow` behoben das nicht (neutral).
- **Messrauschen:** Run-zu-Run-Drift identischer Configs ±6–8 % (c1 139,6 ↔ 161,1). Deshalb zählen
  nur paarweise Verhältnisse pro Prompt; Absolutwerte sind Mediane über viele Läufe.

## 4. Bekannte Grenzen

- **Ein Slot (`parallel 1`):** Concurrency erhöht den Gesamtdurchsatz nicht. 2 Clients serialisieren
  (143 tok/s gesamt); mit `--batch 2` laufen sie parallel, aber zusammen wieder nur 139 tok/s
  (je 71/73). Die Karte ist mit einem Stream gesättigt ⇒ „maximaler Tokenthroughput" = 1 Stream.
- **Draft-Vokabular ist lateinisch/DE/EN/Code-optimiert** (62.363 Token: Latin-Skript + 261 deutsche
  Korpus-Token). CJK/Kyrillisch/Arabisch antworten korrekt, werden aber weniger spekulativ beschleunigt
  (`--add cjk/cyrillic/arabic` erweiterbar).
- **Qualität:** MTP verifiziert gegen das Zielmodell (keine Qualitätsänderung durch Vokabular-Pruning);
  `STRATA_Q4_OPT`/`QFUSE` ändern die Rundungsreihenfolge minimal (Doku: KL ~1e-4..1e-3). Stichproben
  (Palindrome-Code, Durchschnittsgeschwindigkeit 96 km/h, MoE-Erklärung, JSON, Reasoning, Tools,
  Needles) korrekt. Kein formaler Benchmark (MMLU/Perplexity).
- **Thermik/UV:** −160 mV + MCLK 1350 lief in diesem Lauf ~1,5 h unter wechselnder Last ohne Fehler
  (Junction ≤ 87 °C), aber kein 30-min-Dauerlast-Soak. −200 mV crasht nach ~4 min (alte Messung).
- Der 4K-Prefill-Wert (2.809 Token) ist TTFT-/Overhead-dominiert und schwankt (3.900–4.200 tok/s).

## 5. Verworfene Hebel (negative Ergebnisse, reproduzierbar)

| Hebel | Ergebnis |
|---|---|
| offizielle Engine `q4_lite 0.1.75.1` | Decode −17…20 % (118,7 vs 142,6/147,9), Prefill +15 % — durch eigenen Build überholt |
| `--spec 3 / 5 / 6` (auch mit geprunedem Kopf) | 0,95–1,03 (neutral); `--spec 8` −8 % |
| `--mtp-q4 all/proj/head` | −1,3…−1,9 % |
| Draft-Vokabular 14.779 IDs (Korpus) | −1,7 % (Akzeptanzverlust > Byte-Ersparnis) |
| `--suffix-draft 5` | +0,2…1,0 % (neutral) |
| `--spec-min-p 0,4 / 0,6` | neutral/negativ |
| `--kv-grow` | 1,017 / 0,983 (neutral); 79K-Needle 3/3 |
| `--kv fp16` | FAIL (Long-Context-Request scheitert, VRAM) |
| `--vram-reserve-mib 768 / 256 / 128` | 0,99 / neutral / neutral |
| `STRATA_RESIDENT_HEADROOM_GIB=4` | +1,3 % (Rauschen) |
| `STRATA_PF_FUSED_KQ`, `MMQ_KQ`, `QSA_ROWS`, `VERIFY_QDEDUP`, `ADAPT_OVERLAP`, `GR_FUSED`, `SCORES_THREAD`, `MMVF_ROWS`, `HC_Q8=0`, `TSUM`, `EXPDEC`, `QLFUSE`, `SMALL_UNR`, `HNORM stream` | alle ≤±2 % — die gfx11-Defaults sind bereits optimal |
| `--batch 2` (Aggregat) | 139 vs 143 tok/s — kein Durchsatzgewinn |
| `--prefill auto:65536` | neutral (32K) |
| llama.cpp / vLLM / SGLang / ExLlamaV3 (Recherche) | llama.cpp ~35 tok/s (Q4_K_XL/XTX), 106–147 mit IQ4_XS; vLLM/SGLang: Q4_K_XL + 24 GB strukturell unmöglich; ExLlamaV3 auf gfx1100 offen defekt ⇒ kein Engine-Wechsel sinnvoll |

## 6. Systemzustand, den ich geändert habe

- **Neuer Engine-Build** installiert als
  `~/.local/share/strata-local/qwen4-engine-0.1.75.2-q4opt/strata` (Quell-Build, Details + Patch in
  [`BUILD-ENGINE.md`](BUILD-ENGINE.md) und `engine-patch.diff`). Kein offizielles Paket überschrieben.
- **LACT:** neues Profil **`LLM-Qwen4`** (320 W, **−160 mV**, MCLK **1350**) mit Prozess-Regel auf
  `strata` und `auto_switch=true`. Läuft die Engine, schaltet LACT automatisch um; endet sie, zurück auf
  Gaming (−20 mV / 1300 MHz). Bestehendes Profil `LLM` (strata-inkling) unverändert.
- **Strata-Profil `qwen4-q4kxl-128k-tuned`** (Port 8081) — läuft gerade. Start:
  `strata runtime start --profile qwen4-q4kxl-128k-tuned` oder `~/qwen4-q4kxl-128k/serve-tuned.sh`.
  Config: `~/models/qwen4-35b-a3b/run-config-q4kxl-128k-tuned.json`.
- **Neue Dateien:** `~/models/qwen4-35b-a3b/mtp/draft_vocab_{en,latin,latin_de,en_de,corpus}.bin`
  (genutzt: `latin_de`), Experimente/Logs in `~/qwen4-q4kxl-128k/` (`PLAN.md`, `THEORY.md`,
  `ledger.jsonl`, `REPORT.md`, `gate.py`, `bench.py`, `analyze.py`, `soak-v2.sh`).
- **Test-Profile, löschbar:** `hill128`, `hill128b`. Rückbau des Engine-Builds: im Profil wieder
  `~/.local/share/strata-local/qwen4-engine-0.1.73-rdnafix/strata` eintragen.

## 7. Reproduktion (exakt die gemessene Config)

```bash
# Engine bauen: siehe BUILD-ENGINE.md (2 CMake-Patches, ~5 min)
# Server: 128K int8-KV, spec 4, gepruneter Draft-Kopf, auto-Prefill-Chunks, Q8_PACKED=0
strata runtime start --profile qwen4-q4kxl-128k-tuned --wait 600
# LACT schaltet automatisch auf -160 mV / MCLK 1350 (Profil LLM-Qwen4).

cd ~/qwen4-q4kxl-128k
python3 bench.py run configs/bench-final.json --reps 8      # Panel-Median
python3 gate.py all                                          # Chat/Reasoning/Tools/Needles/speed
```

Kern-Argumente: `--prefill auto:32768 --max-context 131072 --kv int8 --spec 4 --spec-min-p 0.5
--mtp-draft-vocab …/draft_vocab_latin_de.bin --vram-reserve-mib 512`, Env `STRATA_Q8_PACKED=0`,
`STRATA_NO_ARENA_THP=1`. Engine: eigener 0.1.75.2-Build (KV_FP8 aus, Q4_OPT an, gfx1100).

## 8. Nicht verifiziert

- Dauerlast: **25-min-Soak** (5× Panel + je 2 Needles + Deutsch-Panel) ohne Fehler/Drift; die Karte lief dabei mit −160 mV/MCLK 1350, Junction ≤ 87 °C. Ein noch längerer Soak (>30 min) fehlt.
- Kein formaler Qualitäts-Benchmark; nur Stichproben + Needles/Reasoning/Tools (alle korrekt).
- Kein Vision-Gate (128K-Profil startet ohne Vision-Tower).
- Community-Zahlen nicht auf identischer Hardware/Messmethode (Windows/32 GB RAM/andere Builds) — nur Einordnung.
- Kein Test über 126K Token (von 131.072).


## 9. Abschluss-Verifikation (05:13, laufender Endzustand)

| Prüfung | Ergebnis |
|---|---|
| Server | Profil `qwen4-q4kxl-128k-tuned`, Port 8081, Engine `0.1.75.2-q4opt`, `generation_ready` |
| c1 Panel (8 Samples) | **156,8 tok/s** (146,9–179,0) |
| Prefill 32K | 4.776 tok/s (frischer Server); 5.316–5.331 warm |
| Needles 50/85/96 % | **3/3 · 3/3 · 3/3** (Prefill 5.363 · 5.204 · 5.232 tok/s) |
| 25-min-Soak | 5/5 Iterationen, c1 153,8–161,5, Deutsch 156,5–160,5, 0 Fehler, Junction ≤ 87 °C |
| LACT | Auto-Profil `LLM-Qwen4` aktiv (−160 mV / MCLK 1350) solange die Engine läuft |

**Plateau:** 16 Runden / ~90 Läufe. Die letzten acht Hebel (spec 3/5/6/8, suffix-draft, kv-grow,
prefill auto:65536, QFUSE-Varianten, SMALL_UNR, GU_NT512, GR_DOWN_RPW, min-p 0,4/0,6,
Default-Vokabular, vram-reserve, headroom) lagen sämtlich innerhalb des Rauschens (±2 %).
Weitere Gewinne erfordern Kernel-Arbeit (MoE-GEMV, Verify-Window), nicht Konfiguration.
