# Runde 2 — Q8_0 + MTP maximale Geschwindigkeit (bis 16:00)

**Ziel (ambitioniert):** ≥100 tok/s Decode @128K-Config (Start: 79), ≥90 @32K, Encode ≥800 tok/s;
verifiziert (Determinismus, Soak, Registry-Gates), PR-Artefakte aktualisiert. Ab 16:00 keine neuen
Experimente, nur die laufende Iteration zu Ende.

**Protokoll (sybil-Skill):** Ceiling zuerst; eine Änderung pro Arm; Kontrollen davor/danach; ≥6 Reps,
Median; A/A-Kalibrierung; Phasen-Drift beachten; Ledger; Gates.

## Community/Upstream-Befunde (community-scan.md, lever-mining.md)

- Kein gemergter Decode-Speedup für unseren Pfad (generisches `strata` + q4_lite-Geometrie) seit f73230d.
- **H2 (Issue #8089, offen, reproduziert):** `STRATA_KV_FP8=1` im q4_lite-Build kostet auf HIP ~25 % Decode
  und ~690 MiB VRAM, obwohl `--kv int8` den Pfad nie fährt. Unser Build hatte die Zeile drin
  (`strata_geometry.cmake:61`). **Fix: `-DSTRATA_NO_KV_FP8=ON` (Patch im Baum), rebuild.**
- **H1 (PR #7957, 05.12.):** Draft-Head-Vokabular beschneiden (`mtp/rt/draft_vocab.bin`) → **+10–11 % Decode**
  auf Qwen4 q4_lite (genau unser Binary-Typ). Mitgelieferte Subsets passen zu unserem 248.320er-Vokabular:
  `en` 40.525 ids, `latin` 62.102, `cyrillic` 58.963.
- PR #8099 (HIP q4_lite decode fixes) wurde vom Autor zurückgezogen (Qualitäts-/Reproduktionsprobleme) —
  die 4 Teile greifen bei uns nicht (wave32, IQ-Formate, Q4_OPT schon aktiv, Q8-Fast-down läuft nicht).
- Kein besserer Drafter; Qwen4-DFlash2 nicht portiert; Registry/Skill unverändert.

## Arme Runde 2

| Arm | Median tok/s | Δ Kontrolle | Urteil |
|---|---:|---:|---|
| **Kontrolle 128K-MTP2 (Phase A)** | **78,59** | – | Basis |
| --mtp-hnorm stream | 70,37 | −10 % | verworfen |
| --lookup-chain 4 | 72,44 | −8 % | verworfen |
| --mtp-q4 proj | 76,06 | −3 % | verworfen |
| --vram-reserve-mib 256 | 73,37 | −6,6 % | verworfen |
| --kv k8v4 | 77,85 | ±0 | Rauschen |
| --suffix-draft 8 | 79,12 | +0,7 % | Rauschen |
| STRATA_PCIE_FRAC=0,7 | 79,27 | +0,9 % | Rauschen |
| STRATA_ADAPT_FETCH=1 | 75,48 | −4 % | verworfen |
| (STRATA_GR_SPLIT=1, DEVICE_HITS, QFUSE, ATTN_SWIZZLE, FUSE_WAIT, SMALL_UNR) | – | – | wegen KV_FP8-Rebuild abgebrochen, werden auf dem neuen Binary nachgeholt |

## Nächste Schritte

1. Rebuild ohne STRATA_KV_FP8 (läuft) → A/B/A alt vs. neu.
2. Draft-Vocab-Subsets (en/latin/corpus) auf dem neuen Binary.
3. Top-Env-Arme (GR_SPLIT, VERIFY_DEVICE_HITS, QFUSE, ATTN_SWIZZLE, FUSE_WAIT, SMALL_UNR) auf dem Sieger.
4. Verifikation: offizieller Bench, Determinismus, Soak, Registry-Lab; Artefakte aktualisieren.

## Standalone-Engine-Port (05.12. verworfen — 06.12. doch gebaut, Nachtrag)

Idee: die separate `strata-q4-lite`-Engine (q4-spezifische Kernel q4_gemv/q4_hc/q4_router/q4_moe) für
gfx906 bauen. Am 05.12. scheiterte der HIP-Pfad an `mma.h` (WMMA) und CUDA-Launch-Attributen. **Über
Nacht wurde der Port über eine rocBLAS-Route doch gebaut** (`build-q4lite-gfx906v3/strata-q4-lite-rocblas`,
0.1.74.2) und lädt das Vendor-Ultra-Pack mit allen Experten in VRAM: Decode **60,1** (Graph + MTP),
Prefill **146** tok/s, 128K stabil — also langsamer als die Generic-Engine (79–83 / 670–786). Der
Q8_0-Pfad bleibt der Speed-Pfad; Details im Ultra-Evidenzordner des Registry-Klons (`40404d0`).

## Arme Runde 2, Teil 2 (11:23–11:54)

Kontrollen der Phase: 78,59 / 77,17 / 79,39 / 79,06 / 79,18 (Mittel ≈ 78,7; Drift ±2 %).

| Arm | Median | Δ | Urteil |
|---|---:|---:|---|
| **KV_FP8-freier Rebuild (#8089)** | 79,36 | +1 % | **neutral auf gfx906** — Issue ist gfx1100-spezifisch; kein VRAM-Delta (7895 Slots gleich) |
| Draft-Vocab `en` (40.525 ids) | 79,91 | +1,5 % | kleiner Gewinn, behalten |
| Draft-Vocab `latin` (62.102 ids) | 79,18 | +0,6 % | für Deutsch/Englisch gemischt okay |
| Draft-Vocab Korpus-Subset (13.515 ids) | 74,81 | −5 % | zu klein → Acceptance bricht; verworfen |
| `--ple-io mmap` | 76,74 | −2,5 % | verworfen |
| `--ple-io ram` | 77,08 | −2 % | verworfen |
| `--ple-row-cache 8388608` | 80,18 | +1,8 % | Kandidat |
| `STRATA_QFUSE=1` | 80,10 | +1,7 % | Kandidat |
| `STRATA_VERIFY_DEVICE_HITS=1` | 79,56 | +1,1 % | Rauschen |
| `STRATA_GR_SPLIT=1` | 78,97 | +0,3 % | Rauschen |
| `STRATA_FUSE_WAIT=2` | 78,67 | ±0 | Rauschen |
| `STRATA_SMALL_UNR=3` | 77,33 | −1,5 % | verworfen |
| `STRATA_GFX906_ATTN_QUERY_SWIZZLE/_REDUCE12` | 78,99 | +0,3 % | Rauschen |
| `STRATA_SPEC_COST=1` | 80,31 | +1,6 % | Kandidat |
| `STRATA_VERIFY_ASYNC_LAUNCH=1` | 78,97 | +0,3 % | Rauschen |
| `STRATA_ATTN_DAILY=1` | 79,22 | +0,5 % | Rauschen |
| `--prefill 8192` | 79,94 | Decode ±0 (Encode offen) | Kandidat für Encode |
| `--lookup-max-t 16` | 76,96 | −2 % | verworfen |
| Standalone-`strata-q4-lite`-Port für gfx906 | – | – | Build scheitert (WMMA/`mma.h`, CUDA-Launch-Attribute) → verworfen |

**Fazit bis hier:** Kein Einzelhebel > 3 %; Decode ist GPU-kernelgebunden (Profil: 18–19 ms GPU-Zeit von
~24 ms/Fenster, Stages: shared+quant 2,2 ms, VRAM-Expert-GEMV 2,7 ms, HC down/up 2,6 ms, out-proj 1,3 ms,
gemv 1,4 ms, head 1,1 ms, QSA 5,4 ms — 30 GDN-Layer à ~0,57 ms). Verbleibende Kandidaten für einen
kombinierten A/B: row-cache 8M, QFUSE, Draft-Vocab en, ggf. Compile-Flag-Rebuild.

## Interleaved A/B (10 Reps, Phase 12:56–12:02)

| Arm | Median | vs Kontrollen (80,23 / 80,48 / 80,14 → Ø 80,28) |
|---|---:|---:|
| Kontrolle 1 | 80,23 | – |
| **Kombi (rowcache 8M + QFUSE + Draft-Vocab en)** | 81,08 | **+1,0 %** |
| Kontrolle 2 | 80,48 | – |
| **Kombi + Tuned-Build** (`-mllvm -amdgpu-early-inline-all=true -mllvm -amdgpu-function-calls=false`, `-march=znver3`) | **82,01** | **+2,2 %** |
| Kombi + latin-Subset | 80,69 | +0,5 % |
| Kontrolle 3 | 80,14 | – |

→ Compile-Flags sind der einzige reproduzierbare Gewinn (~+2 %); portable Variante (ohne `-march`) wird
gegengetestet (queue9). Draft-Vocab `en` bleibt als kleiner Gewinn (+1 %) drin (externe Evidenz PR #7957).

## Bestätigung (queue10, interleaved 10 Reps, 12:07–12:09)

| Arm | Median |
|---|---:|
| Kontrolle | 80,52 |
| **Kombi + Tuned-Build (mit `-march=native` + HIP-Flags)** | **82,32 (+2,2 %)** |
| Kontrolle 2 | 80,75 |

Portable Variante ohne `-march` (queue9): Kontrolle 81,99 / tuned2 81,39 / Kontrolle2 79,61 → kein
reproduzierbarer Gewinn; der Host-CPU-Anteil (`-march=native`, AVX2/FMA für CPU-Pool und Host-Code) macht
den Unterschied. **Finale Config:** Tuned-Build (`-march=native`, `-mllvm -amdgpu-early-inline-all=true`,
`-mllvm -amdgpu-function-calls=false`, `-DSTRATA_NO_KV_FP8=ON`) + `--ple-row-cache 8388608` +
`STRATA_QFUSE=1` + Draft-Vocab `en` (40.525 ids). Probe-Median 82,12–82,56 (10 Reps).

## Finale Verifikation (12:10–12:40)

- **Offizieller Bench 128K (finale Config):** c1 **79,07 tok/s** (86,3/80,3/71,1/77,1/83,0/77,8),
  Prefill 670,4 / 754,5 (4K/32K), TTFT 243 ms.
- **Probe (10 Reps):** 82,12; **32K-Max-Speed-Config:** Probe **82,93**, Bench **77,38**, c2-Aggregat
  **84,3** (87,1/80,2), Prefill 696/763.
- **Determinismus** (`STRATA_DETERMINISTIC=1`, temp 0, Denken aus): 2 Läufe **byte-identisch** (709 Zeichen,
  215 Token).
- **Soak** 12 × (4K+16K) = 24 Requests: **0 Failures**, max. Junction **85 °C**, mem 71 °C, 140 W.
- **Konversations-Cache-A/B** (2 GB statt 10,5 GB): 79,85 vs Kontrollen 81,68/82,08 → **verworfen** (der
  RAM-Druck/Spill hilft nicht; Auto-Größe bleibt).
- **Registry-Lab erneut:** alle sechs Gates bestanden (decode 68,5 tok/s im Thinking-Speed-Gate, Prefill 679,
  Kontext 106.264 Token, Code 58213). Neues Rezept/Run-Record committet, `make check` grün.
- **Strata-`strata_bench.py --long` erneut:** Chat 76,2 / Agent 76,7 tok/s, 4K/16K/32K 785,8/771,6/752,5;
  Report-Ordner aktualisiert und committet.

## Weitere Messungen (12:36–12:45)

- **2 Slots (parallel 2, 32K):** c1 75,7; c2-Aggregat **80,45** (55,2/38,7 pro Stream) — **schlechter** als
  ein Slot (c2-Aggregat 84,3, 87,1/80,2). Bei einer Karte mit vollem Experten-Cache teilen sich die Slots
  Compute/VRAM → ein Slot bleibt die richtige Wahl für die Recipe.
- PLE-Row-Cache-Tuning (16M/32M/Inflight) und Q4/IQ4-Proxy laufen noch; Ergebnisse unten.

## PLE-Cache & Proxy-Messungen (12:39–12:50)

| Arm | Median | Urteil |
|---|---:|---|
| `--ple-row-cache 16777216` | 81,73 | Rauschen (8M bleibt) |
| `--ple-row-cache 33554432` | 81,56 | Rauschen |
| `--ple-inflight 1024` | 82,06 | Rauschen |
| Kontrolle (finale Config) | 81,43 | – |
| Q4_K_XL + tuned Build + MTP2 + Draft-Vocab (Proxy) | 78,47 | ≈ Runde 1 (78,39), Q4 bleibt langsamer als Q8 in der Probe |
| IQ4_XS + tuned Build (Mode-7-Pfad, ohne MTP) | 66,87 | kein Mode-7-Durchbruch (konsistent mit Runde 1) |

## Letzte Arme (12:59–13:02)

| Arm | Median | Urteil |
|---|---:|---|
| Kontrolle (frischer Server) | 80,27 / 80,89 | – |
| `draft_costs: true` (gelernte Fensterkosten) | 79,48 | neutral, nicht übernommen |
| 20-Reps-Probe nach 45-Zyklen-Soak (1. Lauf) | **75,04** | Konversations-Cache-Spills (13,5 GB SSD) + Wärme; frischer Server 80–82; im 2. 45-Zyklen-Lauf danach 83,63 (siehe unten) |

**Sustained-Caveat:** Nach sehr vielen verschiedenen Konversationen füllt sich der RAM-Konversations-Cache
und spillt auf SSD; während der Hintergrund-Schreibvorgänge fällt der Decode auf ~75 tok/s. Im
Normalbetrieb (eine Konversation) bleibt er bei ~80–82. Als Mitigation getestet: kleinerer Cache (2 GB)
→ schlechter; 45-Zyklen-Soak selbst: 0 Failures, 83–85 °C.

## Sustained-Verhalten (13:03–13:26)

| Test | Ergebnis | Urteil |
|---|---|---|
| 20 Zyklen Soak, Kontrolle | Probe 81,61 | kein Einbruch |
| 20 Zyklen + `--conversation-spill-mib 0` (SSD-Tier aus) | 83,65 | im A/B/A nicht bestätigt (79,30 vs 80,77/77,88) |
| 20 Zyklen + `--conversation-cache-slots 1` | 81,57 | neutral |
| 45 Zyklen Soak, Kontrolle (1. Lauf) | 75,04 | Einbruch durch 13,5 GB SSD-Spill + Wärme; frischer Server 80–82; 2. Lauf: 0 Failures, Probe 83,63 |

→ **Keine Config-Änderung**: Der SSD-Spill-Einbruch tritt erst nach sehr vielen verschiedenen
Konversationen auf; im A/B/A auf frischem Server ist `spill0` nicht schneller. Default bleibt.

## Letzte Build-Experimente (13:40–13:47)

| Build-Variante | Median (A/B/A, 10 Reps) | Urteil |
|---|---:|---|
| Tuned (`-march=native` + HIP-Inlining-Flags) = Kontrolle | 82,90 / 82,04 | Referenz |
| Tuned + LTO (`-flto` Host) | 81,99 | kein Gewinn, verworfen |
| Portable (nur HIP-Flags, ohne `-march`) | 81,39 (Kontrolle 81,99) | kein Gewinn → `-march` bleibt |

**Damit sind die Build-Hebel ausgeschöpft:** `-march=native` (+2,2 %) und die zwei AMDGPU-Inlining-Flags
bleiben; LTO, `-fno-math-errno` und weitere Varianten brachten nichts.

## Finaler Dauerlast-Test (13:50–14:07)

45 Zyklen (4K+16K), 0 Failures, Junction 83–85 °C, mem 71–72 °C, 140-W-Cap (LACT, Thermal-Guard aktiv).
**Probe direkt danach: 83,63 tok/s (10 Reps)** — d. h. unter Dauerlast keine Degradation in diesem Lauf
(der frühere 75,04-Wert war eine Ausnahme mit gleichzeitigem SSD-Spill/IO).
