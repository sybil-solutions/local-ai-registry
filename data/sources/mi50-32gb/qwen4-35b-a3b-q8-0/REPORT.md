# REPORT — Qwen4-35B-A3B auf der MI50 (gfx906), Nacht 04./05.12.2026

**Ergebnis: Qwen4-35B-A3B läuft auf der Instinct MI50 32 GB — Q4_K_XL und Q8_0, mit einer selbst für
gfx906 gebauten Strata-0.2.27-q4_lite-Engine; Q8_0 wurde nach dem sybil-Skill optimiert (Decode +48 %),
alle sechs Registry-Gates bestanden, PR-Artefakte liegen bereit.**

## 1. Was gebaut und gepatcht wurde

| Ding | Datei/Commit | Status |
|---|---|---|
| gfx906-Engine (0.1.74.2, q4_lite) aus Strata 0.2.27 | `<data>/build-q4lite-906/strata` | läuft |
| 4 gfx906-Guards (Configure/Compile, ROCm 7.14) | `patches/gfx906-q4lite-guards.patch`, `strata-pr/0001-…patch` | PR-fertig |
| ROCm 7.14 gfx906 (Community-Image) extrahiert | `<rocm-gfx906>` | läuft |
| Q4_K_XL: Trunk + Native-Pack + Profil | `<data>/UD-Q4_K_XL/`, `packs/pack-UD-Q4_K_XL` | fertig |
| Q8_0: Trunk + Native-Pack + Profil | `<data>/Q8_0/`, `packs/pack-Q8_0` | fertig |
| MTP-Drafter-Runtime (aus Unsloth-Sidecar) | `<data>/mtp/rt` (1,9 GB) | fertig |
| Run-Configs (32K und 128K, Q4/Q8) | `~/.local/share/strata/install/strata-qwen4-*.json` | fertig |

Die vier gfx906-Anpassungen (Details im Patch): `STRATA_HIP_GFX906`-Guards in `inkling2/CMakeLists.txt`
und `peer_experts.cpp` (#7787), `cudaErrorInvalidValue`-Mapping und `__forceinline__`-Fallback im
hip_compat-Shim (ROCm 7.14); dazu im finalen Build die optionale `-DSTRATA_NO_KV_FP8=ON`-Auslassung
(#8089, auf gfx906 neutral).

## 2. Messergebnisse (natural stop, Server-Usage, Denken aus, Median aus 6)

| Modell / Config | Decode c1 | Prefill 4K/16K/32K | c2-Aggregat |
|---|---:|---:|---:|
| **Q4_K_XL**, 32K int8, alle 10.240 Experten in 19,92 GiB VRAM | **63,8 tok/s** | 582/734/– | 68,7 |
| **Q8_0**, 32K int8, 8.906/10.240 Experten in 27,72 GiB VRAM | **52,1 tok/s** | 711/750/– | 62,1 |
| **Q8_0 + MTP spec2** (Runde-1-Sieger), 128K int8, 7.895 Slots | **77,0 tok/s** (32K-Run) / 79,4 (128K-Probe) | 696/756/752 | 82,9 |
| Q4_K_XL + MTP spec3 (Proxy) | 77,5 (Probe) | – | – |
| **Strata `strata_bench.py --long`** (128K, 3 Läufe) | 78,2 (chat) / 77,2 (agent) | 783/762/744 | – |

**Ceilings:** HBM 739,1 GB/s, FP16 13,0 TFLOPS (gemessen). Decode-Ceiling Q8_0 = 157–180 tok/s → wir sind bei
**43–49 %**; Encode-Ceiling ≈ 530–730 tok/s → **am/über dem praktischen Ceiling**.

**Wo die Zeit hingeht:** ein 1-Token-Decode-Fenster kostet 15–18 ms (Bandbreite würde ~4,4 ms erlauben) —
die Engine/Karte ist per-Window-kostenlimitiert, nicht bandbreitenlimitiert. Deshalb ist Spekulation der
Hebel: MTP bei K=2 (88 % Draft-Acceptance) verkürzt von ~16,5 auf ~12,2 ms/Token → **+48 %**. K=3/4/5 sind
schlechter (Acceptance fällt schneller als das Fenster wächst), min-p-Tuning und alle getesteten
Env-Schalter (SH_STREAM, HC_Q8, HEAD_MIX_MULTI, LFUSE, QDEDUP, Q4_OPT=0, DEQUANT_WIDE, GDN_CHUNKED) sind
neutral bis schlechter. A/A-Kalibrierung: ±0,6–2 %.

## 3. PR-Artefakte

| Artefakt | Pfad | Status |
|---|---|---|
| Local-AI-Registry: Karte MI50 32 GB | `registry-pr/` (Commit `c833103`, Patch) | PR-fertig, `make check` grün (95 Karten, 525 Rezepte, SDK) |
| Registry-Rezept Qwen4-35B-A3B Q8_0 128K + Run-Record | im selben Commit | sechs Gates bestanden (decode 65,9 tok/s, prefill 680, Kontext 106.264 Token, Code gefunden) |
| Strata-PR 1: gfx906-Build-Guards | `strata-pr/0001-gfx906-q4-lite-guards.patch` (Commit `fd8c73f`) | PR-fertig |
| Strata-PR 2: Community-Bench-Report | `strata-pr/0002-bench-results-mi50-qwen4.patch` (Commit `f75d2a5`) | PR-fertig |
| Issue-#7787-Kommentar | `strata-pr/ISSUE-7787-comment.md` | Text fertig |

Ein `gh auth`/SSH-Zugang existiert auf dieser Maschine nicht — die Patches sind fertig zum Push aus einem
authentifizierten Klon (`git am`), die PR-Texte liegen daneben.

## 4. Betrieb

Seit 06.12. 01:00 läuft auf `http://127.0.0.1:8082` der **Ultra-Pack-Server** (Standalone-Engine,
`Qwen4-35B-A3B-Ultra.strata`, 128K, int8-KV, `STRATA_Q4_GRAPH=1`; siehe Nachtrag unten). Der
Q8_0-MTP-Server (Generic-Engine, schnellster Decode) läuft auf Wunsch auf 8080/8081/8082 — es darf
immer nur **ein** Server laufen (der Ultra-Pack belegt allein ~31,6 GiB VRAM).
Start/Stop:

```bash
export PATH=<home>/.local/share/strata/terminal/current/bin:$PATH
# 128K Q8_0 + MTP (endgültige Config)
strata serve --profile ~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q8_0-128k.json --port 8082
# 32K Q8_0 + MTP
strata serve --profile ~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q8_0.mtp2.json --port 8081
# Q4_K_XL (alle Experten in VRAM, ohne MTP)
strata serve --profile ~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q4_k_xl.json --port 8080
```

- 140-W-Cap ist in LACT persistiert (`power_cap: 140.0`); LACT muss laufen (es hält/regelt den Cap).
- Thermal-Guard: `/tmp/thermal_guard.sh` (stuft bei ≥92 °C Junction in 15-W-Schritten herunter, Log
  `logs/thermal.log`); unter Volllast gemessen: 70–85 °C Junction, 55–68 °C Edge, 129–140 W.
- Bench-Harness: `<data>/bench/{bench.py,probe.py,arm.sh}`; Ledger
  `bench/ledger.jsonl`, Arme `bench/arms.jsonl`.

## 5. Offene Punkte

- **MTP verändert den Tokenstrom** (Spekulation): die Decode-Zahlen sind damit gemessen; die Gates
  (chat/reasoning/tools/context) laufen mit MTP. Ein Greedy-Äquivalenztest MTP vs. ohne MTP wäre die
  nächste Gate-Stufe.
- **Q4_K_XL / Q8_0 nehmen auf gfx906 den CUDA-Layout-Expertenpfad** (Mode 7 ist IQ-only). Der IQ4_XS-Pack
  (gleiche Qualitätsklasse) wurde getestet: +2,7 % gegen Q4_K_XL (68,49 vs 66,71, ohne MTP) — kein
  Durchbruch durch den IQ-Pfad.
- **Loop-Adapter** (`Qwen4-35B-A3B-Loop.safetensors`) und **Vision** wurden nicht angefasst.
- Registry-PR braucht einen authentifizierten Push; der Patch ist gegen den aktuellen `main` des
  Registry-Repos formatiert (zuletzt validiert: `git am` + `make check` auf frischem Klon grün).

## 6. Gates & Stabilität (Nachtrag)

- **Determinismus:** mit `STRATA_DETERMINISTIC=1` sind zwei Greedy-Läufe (temp 0, Denken aus) auf der
  MTP2-128K-Config **byte-identisch** (709 Zeichen / 215 Token).
- **MTP vs. ohne MTP:** erwartungsgemäß **nicht identisch** (215 vs. 306 Token) — Spekulation verändert den
  Tokenstrom; die Zahlen sind mit MTP gemessen, die Registry-Gates laufen mit MTP.
- **Soak:** 12 Runden × (4K- und 16K-Prefill + Decode) auf der 128K-Config = 24 Requests: **0 Failures,
  0 GPU-Faults**, Junction max. **84 °C**, HBM max. 71 °C, 128–140 W. Der Thermal-Guard musste nie eingreifen.
- **Registry-Lab:** sechs Gates bestanden (load/chat/reasoning/tools/context/speed), Kontext-Gate bei
  106.264 von 131.072 Token, Code exakt gefunden.
- **Q4_K_XL + MTP2 (Proxy):** 78,4 tok/s (Probe) gegenüber 66–68 ohne MTP.

### Bonus: IQ4_XS-Test (gfx906-Mode-7-Pfad)

Q4_K_XL und Q8_0 nehmen auf gfx906 den CUDA-Layout-Expertenpfad (Mode 7 ist IQ-only). Ein UD-IQ4_XS-Pack
(gleiche Qualitätsklasse wie Q4_K_XL, aber IQ-Format) wurde deshalb nachgezogen und wird gemessen —
Ergebnis siehe unten, sobald konvertiert.

**IQ4_XS-Ergebnis (nachgezogen):** Q4_K_XL 66,71 tok/s → IQ4_XS **68,49 tok/s** (Probe, beide ohne MTP,
±gleiche Phase) — **+2,7 %**, also kein Durchbruch durch den IQ-Pfad. Der gfx906-Mode-7-Expertenpfad
greift für die qwen4-Geometrie offenbar nicht (oder die CUDA-Layout-Kernel sind hier schon der Pfad).
Damit bleibt **MTP der einzige große Decode-Hebel** (Q4_K_XL +MTP2: 78,39, +17,5 %).

| Modell (Probe, warm-up-korrigiert) | tok/s |
|---|---:|
| Q4_K_XL, kein MTP | 66,71 |
| IQ4_XS, kein MTP | 68,49 |
| Q4_K_XL + MTP2 | 78,39 |
| Q8_0 + MTP2 (32K) | 82,38 |

---

# Runde 2 (05.12., 11:15–16:00) — maximale Q8_0+MTP-Geschwindigkeit

**Ziel:** ≥100 tok/s @128K (ambitioniert), ≥90 @32K, Encode ≥800. **Ergebnis:** 79,3 tok/s im offiziellen
Bench (86,4/80,9/71,4/77,1/83,9/77,6), Probe 82,6 (10 Reps), Encode 670/757 (4K/32K). Der Tuned-Build
brachte **+2,2 % im interleaved A/B** gegen die Kontrollen derselben Phase (80,52/80,75 → 82,32); die
absoluten Zahlen liegen bei 79,1–79,3 (Bench) und 82,1–82,6 (Probe). Das ambitionierte 100er-Ziel wurde
**nicht** erreicht — der Grund ist gemessen, nicht geraten (siehe Profil).

## Was die Runde gebracht hat (verifiziert, interleaved A/B, 10 Reps)

| Änderung | Effekt | Beleg |
|---|---:|---|
| **Tuned-Build**: `-march=native` + `-mllvm -amdgpu-early-inline-all=true` + `-mllvm -amdgpu-function-calls=false` | **+2,2 %** | Kontrolle 80,52 / Kandidat 82,32 / Kontrolle 80,75 (queue10) |
| Draft-Head-Vokabular `en` (40.525 statt 248.320 Zeilen, `mtp/rt/draft_vocab.bin`) | +1,0–1,5 % | queue7: 81,08 vs Kontrollen 80,23/80,48 |
| `--ple-row-cache 8388608` (statt 1M) | +1,5 % (Kandidat) | queue6: 80,18 vs ~79 |
| `STRATA_QFUSE=1` | +1,5 % (Kandidat) | queue6: 80,10 vs ~79; im Kombi-A/B mit row-cache + Draft-Vocab zusammen +1,0 % |
| `-DSTRATA_NO_KV_FP8=ON` (Issue #8089) | **neutral auf gfx906** (79,36 vs 79,06; gleiche 7895 Slots) | Issue ist gfx1100-spezifisch |
| `--ple-io mmap/ram`, `--kv k8v4`, `--lookup-chain/-max-t 16`, `--mtp-hnorm stream`, `--mtp-q4 proj`, `--vram-reserve-mib 256`, `STRATA_GR_SPLIT`, `STRATA_VERIFY_DEVICE_HITS`, `STRATA_FUSE_WAIT`, `STRATA_SMALL_UNR`, `STRATA_ATTN_DAILY`, `STRATA_SPEC_COST`, `STRATA_VERIFY_ASYNC_LAUNCH`, `STRATA_GFX906_ATTN_*`, `STRATA_ADAPT_FETCH`, `STRATA_PCIE_FRAC` | −5 … +1,6 % | alle ≤ Rauschen oder schlechter; Details in `round2/PLAN.md` |

**Finale Config:** Tuned-Build (gfx906, q4_lite, ohne fp8-KV), `--ple-row-cache 8388608`, `STRATA_QFUSE=1`,
Draft-Vocab `en`, 128K, int8-KV, MTP `--spec 2`.

**Verifikation:** offizieller Bench c1 **79,29 tok/s** @128K (86,4/80,9/71,4/77,1/83,9/77,6; frühere
Reproduktion 79,07), Prefill 669,5/756,6 (4K/32K); **32K-Max-Speed-Config: Probe 82,93, Bench 77,38, c2-Aggregat 84,3, Prefill 696/763**;
Determinismus mit `STRATA_DETERMINISTIC=1` **byte-identisch**; Soak 12× (4K+16K) und **45 Zyklen** (4K+16K)
ohne Fehler (Junction 83–85 °C); Registry-Gates erneut bestanden. Konversations-Cache-A/B (2 GB statt 10,5 GB): 79,85 vs 81,68/82,08
→ verworfen (RAM-Druck/Spill hilft nicht).

## Warum nicht 100 tok/s: das Profil (STRATA_DECODE_TIMING + STRATA_VERIFY_PROFILE)

Ein Decode-Fenster (T≈1,5–1,8 Token) kostet **24 ms**, davon **18–19 ms GPU-Zeit** — die Engine ist auf
dieser Karte GPU-kernelgebunden, nicht bandbreitengebunden:

| GPU-Stage (ms/Fenster) | Wert |
|---|---:|
| GDN-Layer (30×) gesamt | ~17 |
| davon shared+quant / VRAM-Experten-GEMV / HC down+up / out-proj / gemv / head | 2,2 / 2,7 / 2,6 / 1,3 / 1,4 / 1,1 |
| QSA-Layer (10×) gesamt | ~5,4 |
| Host (per-layer CPU) | 1,6–3,1 |
| Draft (MTP) | 1,7 |

Die Theorie-Ceilings (180 tok/s @4K, 157 @32K, **~136 @128K-KV**) gelten für perfekte GEMV-Kernel; die generischen q4_lite-Kernel
erreichen auf gfx906 (wave64, keine Matrix-Cores) nur einen Bruchteil davon, und die Fensterkosten sind
fix. Der separate, q4-spezifische `strata-q4-lite`-Engine-Port war am 05.12. an WMMA/`mma.h` gescheitert;
über Nacht wurde er über eine rocBLAS-Route doch gebaut (siehe Nachtrag) — er läuft, decodiert aber
nur mit ~60 tok/s und prefilled mit ~146 tok/s, also **langsamer** als die Generic-Engine. **Praktisches Ceiling dieser
Engine auf dieser Karte: ~80–85 tok/s** (wir sind bei 79–82, also ~95 % davon).

## Community/Upstream

- Kein gemergter Decode-Speedup für unseren Pfad in 0.2.28/main; PR #8099 (HIP q4_lite-Fixes) wurde vom
  Autor zurückgezogen; Issue #8089 (KV-FP8) ist gfx1100-spezifisch.
- Bestätigt hilfreich: Draft-Head-Pruning (PR #7957, +10 % auf 2×5070Ti; bei uns +1–1,5 %, weil unser
  Draft-Head-Anteil kleiner ist), die Build-Guards (#7787/#7788-Reporter) und `-march`-Host-Optimierung.

## Weitere verifizierte Messungen (Runde 2, 12:35–14:07)

| Test | Ergebnis | Urteil |
|---|---|---|
| 32K-Max-Speed-Config (finale Optionen) | Probe **82,93** (10 Reps), Bench 77,38, c2-Aggregat 84,3, Prefill 696/763 | 32K ≈ 128K im Decode; Encode minimal besser |
| 2 Slots (`parallel 2`, 32K) | c1 75,7; c2-Aggregat **80,45** (55,2/38,7 pro Stream) | **schlechter** als 1 Slot (84,3) → ein Slot bleibt |
| Konversations-Cache 2 GB statt 10,5 GB | 79,85 vs 81,68/82,08 | verworfen (RAM-Spill hilft nicht) |
| PLE-Row-Cache 16M / 32M / Inflight 1024 | 81,73 / 81,56 / 82,06 vs Kontrolle 81,43 | Rauschen; 8M bleibt |
| Q4_K_XL + tuned Build + MTP2 (Proxy) | 78,47 | ≈ Runde 1; Q8 bleibt in der Probe schneller |
| IQ4_XS + tuned Build (ohne MTP) | 66,87 | kein Mode-7-Durchbruch (konsistent mit Runde 1) |
| **45-Zyklen-Soak (4K+16K)** | **0 Failures**, 45 Zyklen, Junction 83–85 °C, mem 71–72 °C | stabil |
| 20-Reps-Probe direkt nach dem Soak | **75,04** (frischer Server davor: 80,27 / 82,12) | Konversations-Cache-Spills (13,5 GB auf SSD) + Wärme |
| Sustained-Test 20 Zyklen: Kontrolle / `--conversation-spill-mib 0` / `--conversation-cache-slots 1` | 81,61 / 83,65 / 81,57 | kein Einbruch bei 20 Zyklen; spill0 im A/B/A nicht bestätigt (79,30 vs 80,77/77,88) → Default bleibt |
| **Abschluss-Probe (frischer finaler Server, 10 Reps)** | **82,56** | reproduziert 82,1–82,9 |
| **Finaler 45-Zyklen-Soak + Probe** | **0 Failures**, 45 Zyklen, 83–85 °C; Probe danach **83,63** | keine Degradation unter Dauerlast |
| **Abschluss-Bench (offiziell, 6 Reps)** | **79,29** (86,4/80,9/71,4/77,1/83,9/77,6), Prefill 669,5/756,6 | reproduziert 79,07 |
| Registry-Lab erneut (13:36) | alle 6 Gates, 65,9 tok/s Speed-Gate, 680 Prefill, Kontext 106.264 | konsistent |

**Fazit:** Die finale Config (tuned Build + Draft-Vocab en + row-cache 8M + QFUSE, 128K, int8-KV, MTP
spec 2) ist der beste verifizierte Stand: **Probe 82,1–82,6 (10 Reps), Bench 79,1–79,3 @128K, 77,4 @32K**,
Encode 670–786, deterministisch. Unter Dauerlast: 12×- und zwei 45-Zyklen-Soaks ohne Fehler; die Probe
nach dem zweiten 45-Zyklen-Soak lag bei **83,6**, nach dem ersten (bei gleichzeitigem SSD-Spill) bei 75,0 —
der Ausreißer ist IO-bedingt, nicht systematisch. Das ambitionierte 100-tok/s-Ziel bleibt außerhalb der
Reichweite dieser Engine auf gfx906 (GPU-kernelgebunden; praktisches Ceiling ~80–85).


---

# Nachtrag 06.12. — Ultra-Pack-Pfad (Standalone-Engine, vom Nutzer gebaut)

Über Nacht wurde der **separate q4_lite-Engine-Port doch geschafft**: `strata-q4-lite` 0.1.74.2 für
gfx906 (`<data>/build-q4lite-gfx906v3/strata-q4-lite-rocblas`, rocBLAS-Route statt
der WMMA-Kernel) lädt das **Vendor-Pack `Qwen4-35B-A3B-Ultra.strata`** (28,08 GB, q4_lite-Geometrie,
laut Vendor-Harness 97,62 % Token-Match) mit **allen 10.240 Experten in VRAM** (31,60 von 31,98 GiB
belegt) und bedient 128K stabil. Messungen (Detail-Evidenz im Registry-Klon, Commit `40404d0`,
`data/sources/mi50-32gb/qwen4-35b-a3b-ultra-128k/`):

| Metrik | Ultra-Pfad (Standalone) | Q8_0-Pfad (Generic-Engine) |
|---|---:|---:|
| Decode, kurz (6 Proben) | 51,3 Baseline → **60,1** mit `STRATA_Q4_GRAPH=1` + MTP | **79–83** |
| Decode bei 112K Kontext | 50,7 (408 Token) | n. g. (nicht mit vollem KV gemessen) |
| Prefill 4K / 16K / 32K | 146,9 / 146,3 / 146,0 | **670 / 772 / 753** |
| Recall 112K / 127K (echter Code) | gefunden (Note bei 50 % Tiefe) | – |
| Zweiter Turn (Prefix-Reuse) | TTFT 0,4 s, 48,2 tok/s | – |

**Einordnung:** Der Ultra-Pack ist der **Qualitäts-Tier** (Vendor-Pack, keine öffentlichen Gewichte →
kein Registry-Recipe, nur Evidenz); der **Q8_0-GGUF-Pfad bleibt der Speed-Pfad** (2× Decode, 4,6×
Prefill). Der Standalone-Engine-Port allein hebt die Geschwindigkeit auf dieser Karte also nicht —
sein gfx906-GEMM-Pfad (rocBLAS) ist im Prefill deutlich langsamer als die generischen Kernel.
Damit bleibt die Aussage „praktisches Ceiling der Generic-Engine ~80–85 tok/s" gültig; die
100-tok/s-Frage wäre erst mit einem *schnellen* q4-spezifischen Kernelpfad neu zu stellen.
