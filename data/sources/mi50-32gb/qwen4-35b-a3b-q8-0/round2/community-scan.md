# Community-/Upstream-Scan (Stand 05.12.2026, 11:45Z) — Qwen4-35B-A3B Q8_0 + MTP auf 1× MI50 32GB (gfx906)

> **Nachtrag (05.12., 14:00):** Dieser Scan ist ein Schnappschuss von 11:45Z. Die Messung danach hat die
> Erwartungen korrigiert: **H2 (KV-FP8)** ist auf gfx906 **neutral** (79,06 vs 79,36 tok/s, gleiche 7.895
> Slots), **H1 (Draft-Vocab `en`)** brachte +1–1,5 % (nicht +10 %), PLE-IO (`mmap`/`ram`) war −2 bis −2,5 %,
> der 2-Slot-Betrieb schlechter. Finale Ergebnisse und alle Arme: `round2/PLAN.md` bzw. `REPORT.md`.

**Auftrag:** Was hat Community/Upstream seit 04.12.2026 an Qwen4-/q4_lite-/gfx906-Geschwindigkeit veröffentlicht, das
wir heute noch testen können. Nur Recherche; nichts gebaut, keine GPU-Last. Alle lokalen Pfad:Zeile-Belege relativ zu
`/tmp/strata-027` (Strata 0.2.27, f73230d) bzw. als URL.

> **Teil 1 (dieser Stand) beantwortet zuerst die dringendste Frage:** Gibt es seit f73230d einen konkreten
> Decode-Speedup für q4_lite auf AMD/gfx906 — und was ist mit PR #8099. Teil 2 (Rest) folgt nach 12:30.

---

## 0. Direktantworten (Zeitdruck)

**F1: Konkreter, heute testbarer Decode-Speedup für q4_lite auf AMD/gfx906 aus main/Forks seit f73230d?**
- **Aus Strata-main: nein, nichts Gemergtes, das unseren Binary-Pfad (generisches `strata`-Programm mit
  `-DSTRATA_GEOMETRY=q4_lite`) auf AMD schneller macht.** `main` ist 221 Commits vor f73230d (f60fcb31, Merge
  v0.2.28); die Decode-Commits sind entweder CUDA-only oder betreffen nur das separate `strata-q4-lite`-Programm.
- **Aber ein konkreter, ungemergter Upstream-Befund ist ein direkter Kandidat:** Issue **#8089** (05.12. 07:53Z):
  `STRATA_KV_FP8=1` im q4_lite-Build kostet auf HIP **~25 % Qwen4-Decode** (4K: **191 → 147 tok/s**) und ~690 MiB
  VRAM. Erste schlechte Commit: `03481d53a` (Merge f-0226-q4-kv). *Unser* Build hat die Zeile drin
  (`engine/cmake/strata_geometry.cmake:61`, greift weil `-DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite` in
  `build-q4lite-906/CMakeCache.txt`). **1 Zeile entfernen + rebuild (~7 min) = größter heute testbarer Hebel.**
  Beleg: https://github.com/Niko1221/Strata/issues/8089
- **Zweiter Kandidat ohne Neubau:** Draft-Head-Vokabular beschneiden (`--mtp-draft-vocab`, s. Hebel H1) — +10–11 %
  auf Qwen4 q4_lite gemessen (PR #7957, 05.12.).
- **Forks:** keine neue Decode-Arbeit seit gestern gefunden. `alesha-pro/qwen4-opt` endet 04.12. 11:48Z mit
  Docs-Commit; der Speedup (`0d42d69f1a`) ist in 0.2.27 bereits als `STRATA_Q4_OPT` portiert und in unserem Build
  **aktiv** (`STRATA_ENABLE_CUDA=ON` ⇒ `strata_geometry.cmake:49-50`; Rundlauf-Ledger bestätigt `Q4_OPT=0` = −7 %).
  `romeo5353535353-ui/gfx906` letzter Commit 08.11.; `mixa3607/Strata` existiert nicht (nur Docker-Image-Autor).

**F2: PR #8099 zurückgezogen — Nachfolger/Ersatz?**
- **Kein Nachfolger, kein Merge.** Autor Zenon-Chen hat #8099 am 05.12. 09:38Z selbst geschlossen: im Realbetrieb
  (16 GB RAM, file-backed mmap-Arena) Qualitätsverlust (Repetitionsschleifen) und der Speedup reproduzierte nicht;
  „withdrawing until the quality issues are root-caused“
  (https://github.com/Niko1221/Strata/pull/8099). Die 4 Teiländerungen einzeln bewertet:
  1. `rdna_gr.cu` wave32-DPP-Fix — **gfx906 ist wave64, nicht anwendbar** (nützt RDNA3+).
  2. `iq_kernels.cu` expdec-Zeilengeometrie (2048/512) — betrifft IQ-Formate, **nicht unsere Q8_0-Experten**.
  3. `STRATA_Q4_OPT=1` auch für HIP — **bei uns schon aktiv** (s. o.), also kein Delta.
  4. `STRATA_GR_Q8_DOWN_RPW` (Rows per Warp der HC-down-Reads) — **greift bei uns nicht**: Engine-Log sagt
     `strata hc: CUDA0: the hyper-connection read runs as staged` (bf16 staged, nicht Q8), d. h. der Q8-Fast-down-
     Kernel läuft nicht. (Damit ist auch der in 0.2.28 gemergte `STRATA_GR_DOWN_RPW`, Commits `ba384c84` +
     `9f7f0a99`, für uns voraussichtlich **wirkungslos** — nicht portieren, bevor das Log nicht Q8-HC zeigt.)
- **Ersatz für den KV-FP8-Teil ist #8089** (offen, kein Maintainer-Fix): Workaround = Compile-Define wegnehmen.

---

## 1. Priorisierte Hebel (was, wo belegt, erwarteter Nutzen, Aufwand/Risiko)

Reihenfolge = erwarteter Nutzen pro Zeitrisiko. Alle Zahlen sind Fremd-Evidenz; auf gfx906 unverifiziert.

### H1 — MTP-Draft-Head-Vokabular beschneiden (`--mtp-draft-vocab` / `mtp/rt/draft_vocab.bin`)
- **Was:** Unser `mtp/rt` enthält **kein** `draft_vocab.bin` (nur `dense.bin`, `dense.txt`, `experts.bin`,
  `experts.txt`; geprüft in `<data>/mtp/rt/`). Engine-Log bestätigt „full head“:
  `expert cache auto: … (+7 MiB for the draft head …)` statt eines eigenen Subset-Heads. Damit liest **jeder
  Draft-Schritt das volle 248.320-Zeilen-lm_head** (Q8_0 ≈ 0,51 GB) statt eines Subsets.
- **Beleg Community:** PR #7957 (05.12. 09:52Z, Qwen4-35B-A3B UD-IQ4_XS, q4_lite, 2×5070 Ti):
  „the shipped latin `draft_vocab.bin` subset works for Qwen4 as is (same vocabulary): decode **+10 / +11 / +11 %** →
  295 / 277 / 268 tok/s“. https://github.com/Niko1221/Strata/pull/7957
- **Beleg Code:** `engine/src/core/mtp.cpp:940-1013` (Subset-Datei wird als Draft-Head-Kopie geladen; ohne Datei
  volle Head, Zeile 1012 Hinweis) und `docs/DETAILS.md:390` (`--draft-vocab en|cyrillic|fr|latin`).
  Die mitgelieferten Subsets sind token-id-Listen für **genau unseren** 248.320er-Vokabular:
  `terminal/data/draft_vocab_latin.bin` = 62.102 ids (max id 248.319), `draft_vocab_en.bin` = 40.525,
  `draft_vocab_cyrillic.bin` = 58.963, default = 106.299.
- **Umsetzung (0 Code):** `terminal/data/draft_vocab_latin.bin` → `mtp/rt/draft_vocab.bin` kopieren **oder**
  `--mtp-draft-vocab /tmp/strata-027/terminal/data/draft_vocab_latin.bin` in die Engine-Args. Für deutschen Text
  `latin` (de/es/fr/pl) statt `en` (sonst bricht die Acceptance bei Umlauten ein). Englischer Benchmark-Text: `en`
  ist nochmal 1,5× kleiner.
- **Zusatzbelege:** `docs/UNSLOTH_Q4.md:117-121` beschreibt genau diesen Schritt für Unsloth-UD-Builds („then copy
  `terminal/data/draft_vocab.bin` to `mtp/rt/`“) — unser `mtp/rt` wurde aber manuell mit `tools/qwen4_mtp_rt.py`
  gebaut, daher fehlt die Datei und der volle Head läuft. `docs/DETAILS.md:390` nennt für dieselbe Mechanik
  (allerdings auf einer RTX PRO 5000/IQ3_S) **Deutsch 211,7 → 233,6 tok/s (+10,3 %) mit `latin`** — Deckungsgleich
  mit PR #7957. PR #7957 nutzt ausdrücklich das **generische `strata.exe` in q4_lite-Geometrie** („q4_lite engine
  0.1.74 (`strata.exe`)“) — also exakt unser Binary-Typ.
- **Erwartung:** +7–11 % Decode (1 Window = 2 Draft-Schritte × 0,51 GB Head-Read; 62k-Subset spart ~0,75 GB/Window
  ≈ 1 ms von ~23 ms/Runde). **Risiko:** Acceptance sinkt für Zeichen außerhalb des Subsets (CJK ~0); Greedy-Antworten
  ändern sich nicht (Target verifiziert voll). VRAM: +~135 MiB für den Subset-Head ⇒ −~18 Expert-Slots (bei 98 %
  Hit-Rate egal). **Aufwand: 5 min.**

### H2 — Engine ohne `STRATA_KV_FP8=1` neu bauen (Issue #8089)
- **Was:** `engine/cmake/strata_geometry.cmake:60-61` kompiliert in **jede** Nicht-Default-Geometrie FP8-KV-Zweige
  (`qsa_decode_attn.cu` `load8_q8`/`Q8_CODE`, `kv_q8.cu`, Prompt-Attention). Auf HIP gfx1100 kostete das ~25 %
  Decode, obwohl nur `--kv int8` benutzt wird; VRAM +690 MiB.
- **Beleg:** https://github.com/Niko1221/Strata/issues/8089 (A/B-Tabelle: v0.2.27 154/141 tok/s; v0.2.27 ohne die
  Zeile 196 tok/s; erster schlechter Commit `03481d53a`). Kein Fix auf main (Datei nicht im 221-Commit-Diff
  f73230d…f60fcb31 enthalten).
- **Umsetzung:** Zeile 61 auskommentieren (oder `option(STRATA_KV_FP8 ... OFF)`), `./build-strata-gfx906-q4lite.sh`
  neu; Build ~5–7 min laut #7787-Kommentar. Unser Binary:
  `<data>/build-q4lite-906/strata` (28,3 MB, 02:32).
  **Konkret:** der Build-Skript erzeugt den Patch bei `build-strata-gfx906-q4lite.sh:80` (`cat > "$PATCHFILE"`);
  dort einen 4. Hunk auf `engine/cmake/strata_geometry.cmake` anhängen
  (`-  add_compile_definitions(STRATA_KV_FP8=1)`), oder direkt nach dem rsync
  `sed -i 's/^  add_compile_definitions(STRATA_KV_FP8=1)/  # KV-FP8 off (#8089)/' "$SRC/engine/cmake/strata_geometry.cmake"`
  einfügen. Danach muss das CMake-Status-Log weiter `strata: compiled geometry q4_lite` zeigen (Define ist dann weg).
- **Erwartung:** unbekannt für gfx906, aber am gfx1100 war es der **größte Einzelverlust** in 0.2.27. Wenn analog:
  +10–25 % Decode. **Risiko:** mittel (Compile-Zweig; `--kv fp8` fällt weg — nutzen wir nicht). A/B mit
  identischen 6 Natural-Stop-Proben. **Aufwand: 15 min + Bench.**

### H3 — PLE-Tabelle aus RAM/mmap statt `direct`-SSD-Reads (`--ple-io ram` bzw. `mmap`)
- **Was:** Default ist `--ple-io direct` (`engine/src/program/generate.cpp:832`, Hilfe `:1255`): **unbuffered
  Random-Reads der PLE-Tabelle an der OS-Cache vorbei**. Qwen4: `per_layer_token_embd.weight` liegt in shard 2
  (`docs/QWEN4_35B.md:34-35`), 160.003.584 Zeilen à 170 B (Q8_0-Row, `engine/include/strata/kernels/ngram.hpp:55`)
  = 21,76 GB. Pro Token werden **16 PLE-Zeilen** gelesen (`PLE_N_HEADS=16`, `ngram.hpp:39-40`; „a token's PLE rows“,
  `generate.cpp:3512`), inkl. der Draft-Token des MTP; der Engine-Start bestätigt `PLE on, table 160003584 rows`.
- **Beleg:** Unser Engine-Log zeigt nur den Startup-Probe `PLE direct read probe: 34.320 rows/s (fine)` — das sind
  **29 µs pro Zeile**. Ohne Prefetch wären 16 Zeilen/Token ≈ 0,46 ms/Token; pro MTP-Runde (3 Verify- + 2 Draft-Token)
  ≈ 80 Zeilen ≈ 2,3 ms. **Aber:** die Engine liest die PLE-Zeilen standardmäßig **voraus** („the PLE rows of the
  next window's tokens, read ahead (as the MTP's draft does)“, `generate.cpp:23346`; `--no-ple-prefetch` ist nur ein
  A/B-Arm, `:1471`), und `ngram.hpp:941` nennt „sixteen SEPARATE page faults into a 26.8 GB mapping“. Erwartung daher:
  ein Teil der Latenz ist versteckt, ein Teil (Draft-Zeilen, Cache-Misses) nicht.
- **Umsetzung:** Flag `--ple-io mmap` (page cache, kein Lock, risikoarm) und danach `--ple-io ram` (lockt 21,76 GB;
  62 GB RAM vorhanden, Expert-RAM-Arena ~7,5 GB → passt). **Erwartung:** 0–8 % Decode (wenn Prefetch es voll
  versteckt: ±0 → sofort verwerfen). **Risiko:** niedrig mit `mmap`, mittel mit `ram`. **Aufwand: 5 min.**
- Zusatz: `--ple-row-cache` (Default 1 M Zeilen, `generate.cpp:834`) ist der billige A/B-Nachbar. **Wichtig:**
  Community nutzt für gfx906 „PLE in RAM“ als Final-Config (romeo5353535353-ui, Branch `bench/2026-10-19-2x-mi50`,
  Commit `4591524701` „final configuration (split 24, PLE in RAM)“) — gfx906-Evidenz, dass der PLE-Pfad dort zählt.

### H4 — Adaptive Speculation opt-in (`STRATA_SPEC_COST=1`, `STRATA_SPEC_ADAPT_EVERY`/`_WARM`)
- **Was:** Die Fensterbreiten-/Draft-Policy läuft per Kostentabelle nur auf sm_86/sm_121 standardmäßig; anderswo
  opt-in. Unsere K=2 fest ist gut (Runde 1: spec2 > spec3/4/5), aber eine **adaptive** Policy könnte je Request
  zwischen 1–3 Drafts wählen.
- **Beleg:** `terminal/data/settings-register.json` Einträge `STRATA_SPEC_COST` („[auto] on by default for some GPU
  architectures only (sm_121 …); opt-in elsewhere“), `STRATA_SPEC_ADAPT_EVERY` (sm_86 default 2),
  `STRATA_SPEC_FIXED` (deterministisch). Kein gfx906-Beleg.
- **Erwartung:** 0–8 %; **Risiko:** niedrig (Env, reversible); **Aufwand:** 10 min (2 Starts).

### H5 — `STRATA_VERIFY_ASYNC_LAUNCH=1` (+ evtl. `STRATA_SIDE_MIXER`, `STRATA_ADAPT_OVERLAP=1`)
- **Was:** Verify-Window-Launches asynchron; Default nur gfx1151 (Windows) (`settings-register.json`,
  `src/core/arch_defaults.cpp:227`), sonst opt-in. Unser Log sagt `adaptive overlap: off`.
- **Beleg:** `terminal/data/settings-register.json` „STRATA_VERIFY_ASYNC_LAUNCH … opt-in elsewhere“;
  PR #8101 nennt es als „not measured“. Kein AMD-Beleg.
- **Erwartung:** 0–3 % (Host-Launch-Overhead); **Risiko:** niedrig (A/B, Greedy-IDs vergleichen);
  **Aufwand:** 5 min.

### H6 — Kleinere Env-/Flag-Arme (billig, niedrige Erwartung)
- **Bit-exakte Decode-Schalter aus den sm_70/sm_86-Sets, die auf gfx906 NICHT per Default gesetzt werden**
  (`docs/DETAILS.md:1503-1515`: die Tabellen gelten nur für NVIDIA-CCs; der Engine-Start loggt für unsere MI50
  „compute capability 9.0“, dafür gibt es keine Default-Tabelle). Kandidaten mit Evidenz: `STRATA_ATTN_DAILY=1`
  (Decode-Attention der Verify-Fenster; GB10: +0,3–1,2 % je Workload, `docs/DGX_SPARK_LINUX.md:120-124`),
  `STRATA_SIDE_MIXER=2`, `STRATA_GR_UP75=1`, `STRATA_GU_SWIGLU=1`, `STRATA_SCORES_HALVE=1`,
  `STRATA_TOPK_SAMPLE=1`, `STRATA_GDN_SPLIT=1`, `STRATA_ADAPT_OVERLAP=1` (bei uns laut Log „adaptive overlap: off“;
  sm_70-Default, überlappt Cache-Adaption mit den Fenstern), `STRATA_ADAPT_LAG=1`/`STRATA_ADAPT_NOWAIT=1`.
  Alle bit-exakt laut Doku ⇒ Greedy-IDs müssen identisch bleiben. **3–5 Starts à 6 Proben, je ±0–2 %.**
- `--vram-reserve-mib 256` → +80 Expert-Slots (schon als `r2-reserve256.log` im Lauf; Hit-Rate ist bereits 96–99 %,
  daher kaum Decode-Effekt, aber 128K-Reserve sinkt).
- `STRATA_GR_UP_WIDE=1`, `STRATA_GR_DOWN_TG=<n>`, `STRATA_GR_NORM_FAST=1`, `STRATA_GR_V3=1`/`STRATA_GR_V3_PF=1`,
  `STRATA_QFUSE_HC_LOCAL=1` — HC-Read-Feintuning, in `engine/src/kernels/cuda/fused_gr.cu:487-1618` vorhanden;
  auf gfx906 ungemessen (gfx906 bekommt den `STRATA_GR_FAST_BUILD`-Pfad, `fused_gr.cu:49-53`; `STRATA_GR_V3` ist
  laut `docs/DETAILS.md:1323` nur auf sm_120-Diskretkarten Default). 3–4 Starts, je ±0–3 %.
- `--adapt-swaps 0` / `--adapt-every 100000` (Expert-Cache churnt weniger) bzw. `STRATA_ADAPT_ASYNC=1` (Log:
  „the asynchronous tier is tried once the session shows…“) — bei 98 % Hit-Rate eher neutral, aber billig.
- `--kv k8v4` (KV 128K: 2,0 statt 2,6 GiB → +~90 Slots; Qualität KL 0.0101 vs 0.0070, `docs/QWEN4_35B.md:80`):
  nur wenn VRAM für Experten wirklich klemmt — tut es bei 98 % Hit-Rate nicht.
- `--lookup-max-t`/`--lookup-chain` sind bereits im Test (`r2-lookupchain4.log`: „lookup chain: 0 of 12 windows“
  → für normalen Chat wirkungslos, nur bei Wiederholungs-/Editiertext).

**Bewusst NICHT empfohlen:** `STRATA_HC_Q8=1` (Runde 1: −3 %), `STRATA_EXPDEC=1` (Formate IQ2/IQ3/Q2_0 mit
n_embd 2560/n_ff 640 — Q8_0 und q4_lite-Geometrie nicht abgedeckt, `docs/EXPERTDEC.md:5-8`), Q4_K_XL-Proxy
(Runde 1 erledigt), Draft-Spec 3–5 (Runde 1 erledigt), `--ple-io ram` auf 72-GB-Karten (dort −18 % bei 4K,
`docs/DETAILS.md:1730` — bei uns andere RAM-Lage, deshalb H3 als Test, nicht als sichere Empfehlung).

### Was den 1-Token-Fenster-Overhead erklärt (Mess-Schritt vor weiterer Optimierung)
Runde 1: T=1 kostet 15–18 ms, Bandbreite erlaubt ~4,4 ms; mit K=2 ~12,2 ms/Token. Die Kandidaten für die
fehlenden ~10 ms: PLE-SSD-Reads (H3), Draft-Head-Reads (H1), CUDA→HIP-Kernelpfad-Effizienz, Host-Launch/Graph.
**Vor den Hebeln 1× messen:** `STRATA_DECODE_TIMING=1` + `STRATA_VERIFY_PROFILE=1` beim Start setzen; das Log
schreibt dann `strata decode timing: adapt wait + verify + commit/emit + draft + adapt join + other` und
`strata decode GPU stages (ms/window)` (`docs/DETAILS.md:369-381`). Damit lässt sich H1/H3 direkt zuordnen
(PLE/Draft-Head-Anteil) statt zu raten.

---

## 2. Was Community/Upstream seit gestern gemacht hat (Belege)

### 2.1 Strata Releases
- **v0.2.28** (05.12. 09:01Z): App/Terminal 0.2.28, Control 0.1.75.0. **Kein neues AMD-Engine-Paket** — nur
  `strata-q4-lite 0.1.74.1` für Apple Silicon; „The other engines are the ones from the earlier releases“.
  Schwerpunkt: Downloads/Scan/Drafting-Auto, Mac-UD-Builds, Intel Arc UD-Angebote. Nichts Engine-Performance für
  AMD. https://github.com/Niko1221/Strata/releases/tag/v0.2.28
- **v0.2.27** (04.12. 20:03Z): „No engine changes“; AMD-RX-6000/7000/9000-Paket 0.1.74.1 fixt nur den
  Long-Chat-Crash #7884. Kein gfx906-Paket (source-only, `docs/OLDER_GPUS.md:300-307`).
- **main `f60fcb31`** = Merge v0.2.28, **221 Commits** vor `f73230d`
  (https://api.github.com/repos/Niko1221/Strata/compare/f73230d...main).

### 2.2 Engine-Commits auf main seit f73230d — für uns relevant?
Alle Decode-/Speed-Commits aus dem Compare-Diff, mit Anwendbarkeit auf unseren Build (generisches `strata`,
`STRATA_ENABLE_CUDA=ON`+`STRATA_HIP_GFX906`, gfx906, Q8_0-Experten, MTP):
| Commit | Inhalt | Für uns |
|---|---|---|
| `ba384c84` + `9f7f0a99` | `STRATA_GR_DOWN_RPW` (HC-down, GGUF Q8-HC): +3 % RTX 5090; `fused_gr.cu` | **nein/unklar** — unser HC-Read ist „staged“ (bf16), Q8-down-Kernel läuft nicht (Log) |
| `34b21d38` | q4lite (HIP): KV-Chunks nach Request gemappt lassen (#7884-Crash) | nein — nur `strata-q4-lite`-Programm |
| `9e73c039` | q4lite elastic KV: erst freier Karten-Speicher | nein — nur `strata-q4-lite` |
| `032fe60b` | q4lite (HIP serve): Speculation auf One-Stream-Graphs default, wenn Drafter geladen (DONE-Zähler) | nein — nur `strata-q4-lite` (unser generisches Programm spekuliert bereits, 88 % Acceptance) |
| `c0120dde` | 16-Warp gate/up+down für **Q8_0**/K-Quants (`STRATA_GU_NT512`), +4,6 % RTX 5090, sm_120/89 default | nein für gfx906 (60 CUs, 128 Blöcke füllen die Karte; auf sm_86 laut Commit **kein** Gewinn) |
| `b6644b8c` + `58763cd3` | q4lite-Decode: multi-block argmax, fused hc read, merge+inject, PLE overlap, router MLP | nein — `engine/src/q4lite/*` (anderes Programm); außerdem CUDA-Pfade |
| `9c6271df`/`46fb5a66`/`076db091`/`f2fb0fef`/`9fd631cf` | int8-Tensor-Core-Prefill, WMMA gfx11/12 | nein für gfx906 (kein WMMA) |
| `9e980497`/`0f533457`/`c0120dde` | Prefill-TC/`STRATA_PF_FUSED_KQD` (Arch-Defaults sm_86/89/120) | nein (Prefill ist bei uns ohnehin am Ceiling) |
| `850921da` | Prefill-Chunk-Default nach Kartengröße (CUDA) | nein |
| `14322b22`, `9cf2ea5e`, `4c8e9343` | `--parallel` Batch-Slots/mehrere Prompts | nein (Single-Slot) |
| `6c13fc83` | q4lite: Runtime-Expert-Usage + Swaps (`--usage-swaps`, `--usage-profile`) | nein — nur q4lite-Programm; für uns gäbe es `--adapt-*` (s. H6) |
| `67e389fd`/`e654c315`/`3a76d45a` | Qwen4-Engine-Version-Gate/Draft-Layer-Download | nein (kein Speed) |
**Fazit:** Auf main ist **kein** gemergter Decode-Gewinn für unseren Pfad. Der einzige AMD/HIP-nahe Decode-Comm
(`GR_DOWN_RPW`) greift wegen des bf16-„staged“-HC-Reads nicht. **Nicht** von 0.2.27 auf main rebasen (Risiko ohne
belegten Nutzen); stattdessen H1/H2/H3 testen.

**Zu den explizit gefragten Dateien:**
- `engine/src/q4lite/` — im 221-Commit-Diff stark geändert (`q4_hc.cu +305`, `q4_glue.cu +96`, `q4_gemv.cu +243`,
  `q4_engine.cu +303`, `q4_mixers_fn.cu +287`, `q4_moe.cu +197`, `q4_router.cu +21`, `q4_mtp.cu +4`), aber das ist
  das **separate `strata-q4-lite`-Programm** (`q4_main.cpp`) — unser Binary ist das generische `strata`-Programm
  (`engine/src/program/generate.cpp`, Target `strata` in unserem Build). Kein Nutzen ohne Programmwechsel.
- `engine/src/core/verify.cpp` — **keine Änderung auf main** (Datei fehlt im Compare-Diff f73230d…f60fcb31). Die
  einzige bekannte verify.cpp-Änderung ist das Profil-Label aus PR #7916 (offen, CUDA) — irrelevant.
- `engine/src/kernels/cuda/fused_gr.cu` (+19/−3): nur der `STRATA_GR_DOWN_RPW`-Block (`ba384c84`/`9f7f0a99`, s. o.),
  Rest der Datei unverändert.

### 2.3 Offene/geschlossene Issues + PRs der letzten 48h (Auswahl, Strata)
- **#8099** ([Engine] HIP q4_lite decode fixes: wsum wave32, expdec row geometry, down-read occupancy) —
  **closed/withdrawn 09:38Z**, kein Nachfolger (Details §0/F2). Autor nennt Qualitäts-Regression bei file-backed
  mmap-Arena und fehlende Output-Paritätstests als Grund.
- **#8089** ([Engine] q4_lite HIP: `STRATA_KV_FP8` kostet ~25 % Decode, ~690 MiB VRAM) — **offen**, kein Fix;
  exakt unser Build-Typ. **Wichtigster Upstream-Fund.**
- **#7788** ([Engine] gfx906 Radeon VII: 0.1.73 ~14 % langsamer als 0.1.62, `ih2 ring buffer overflow`) — offen,
  **kein Maintainer-Fix**; Kommentar (Zuzik01, 05.12. 05:25Z): 0.1.74.2 verweigert sein UD-IQ3_XXS-Modell
  („expert geometry is not whole blocks“) — für unser Q8_0 unkritisch; die 14 %-Regression ist damit ungemessen.
  Für uns relevant nur als Warnung, dass 0.1.73/0.1.74 auf gfx906 einen ungeklärten Regressionspfad hat.
- **#8107** (Benchmark 3090+5060 Ti, Q4_K_XL): MTP K=3 > K=2/4/5/6 um 5–10 % auf 2 Karten; `layer_split` manuell
  statt auto (+Titel). Widerspricht unserer Runde-1-Messung (spec2 gewinnt) — Hardware-/Kontextunterschied, kein
  Handlungsbedarf.
- **#8110** (Qwen4-35B-A3B Uncensored, AD-IQ4_XS): bestätigt die MTP-Arg-Falle für Custom-Builds (MTP wird ohne
  Logzeile verworfen, wenn `model_name` kein Shipped-Name ist, s. #8092/#7970/#8009); Workaround: `--mtp <dir>
  --spec 3 --spec-min-p 0.5` direkt in die Args. Für uns: unser `model_name` ist `qwen4-35b-a3b-ud-q8_0` — prüfen,
  ob das als Shipped-Name gilt; wenn `--mtp` in den Args steht, ist es ohnehin unkritisch (Log zeigt
  „draft layer loaded“).
- **#8104** (0.2.28 SYCL-Defaults: `--kv int8 --kv-resident 32768`, MTP spec 3, DEVICE_LOST): Intel-spezifisch.
- **#7893** (2-GPU-Layer-Split startet ohne MTP, `STRATA_MTP_KEEP=1`): single-GPU nicht relevant.
- **#7966** (q4_lite-Programm: Prefix-Cache-Reset nach >2,2k-Token-Antwort, GDN-Rollback-Fenster): betrifft
  `strata-q4-lite`, nicht unser Programm; Prefill/Agent-Sessions nicht Decode.
- **#8088/#8097** (`q4lite: layer split over two cards, 2–2,5× prefill, conversation cache, VRAM fill`): CUDA-only,
  Multi-GPU; für uns nicht anwendbar (Stager/DMA/Split sind CUDA-Pfade, und wir sind Single-GPU).
- **#7817** (`3.4× faster Qwen4 T=8 Q8 HC-down via RPW=2`), **#7865**, **#7816**, **#7916**, **#8038**, **#8028** —
  alle CUDA/sm_120, nicht AMD. **#8017/#7995** (STRATA_DF_PLE/SPEC_COST Defaults sm_120/121) — nur CUDA.

### 2.4 Forks/Branches (geprüft 05.12. 11:35Z)
- `alesha-pro/Strata`: Branch `qwen4-opt` @ `a8f45982b` (04.12. 11:48Z, nur Docs-Fix). Der einzige Speed-Commit
  `0d42d69f1a` (04.12. 05:24Z, „sm_86 decode/prefill/MTP optimizations“, README: 319,6 tok/s auf 1× RTX 3090) ist
  als `STRATA_Q4_OPT` in 0.2.27 portiert (`engine/include/strata/core/q4_opt.hpp:1`) und in unserem Build aktiv.
  Keine neue Arbeit.
- `romeo5353535353-ui/Strata`: `gfx906` @ `5c16b4c09c` (08.11.), letzte Commits HC-Read (down prefetch, up
  occupancy, `GR_SPLIT`) — die gfx906-HC-Read-Kernels sind in 0.2.27 enthalten (Log: „hc … staged … checked bit for
  bit“). `bench/2026-10-19-2x-mi50` @ `56a6cdc306` (25.10.) mit „final configuration (split 24, PLE in RAM)“ als
  gfx906-PLE-Hinweis. **Keine Arbeit seit gestern.**
- `mixa3607/Strata`: existiert nicht (nur `mixa3607/rocm-gfx906`-Docker-Image, das wir als Build-/Runtime-Image
  nutzen). Kein Fork.
- Weitere neue Forks (API, neueste 30): `aiordanescu/Strata` @ `qwen4-titus-loop`, `Zenon-Chen/Strata`,
  `CodeXTF2/Strata`, `savic-labs/Strata` … — alle `main`-Spiegel; nur Zenon-Chen ist der #8099-Autor.
  **Kein Fork mit neuem qwen4/gfx906-Decode-Code.**

### 2.5 Local AI Registry
- Upstream `main` seit 04.12. 21:00Z: **eine** neue Qwen4-Recipe: `intel-arc-b390-64gb/qwen4-35b-a3b.llama.cpp.512k`
  (Commit `8f8d8f47`, 05.12. 00:18Z; llama.cpp Vulkan + MTP + Vision; tps 28,6 — für uns irrelevant), plus
  Massen-Merge von 37 Alt-Rezepten (`0d803220` etc.). **Keine neue AMD-/gfx906-/MI50-/Radeon-VII-Qwen4-Recipe.**
- Unser eigener Branch `recipe/mi50-qwen4-35b-a3b-strata-128k` (`a029682`, 05.12. 03:40Z) ist im Klon vorhanden:
  Config Q8_0 + MTP2 + int8-KV + 128K, `--prefill 2048 --vram-reserve-mib 512`, **keine Env-Schalter, kein
  `--ple-io`, kein `--mtp-draft-vocab`** — d. h. H1/H3 sind dort noch nicht ausgeschöpft. Die Runde-1-Arms
  (`PLAN.md`) haben spec 2–5, min-p, LFUSE, SH_STREAM, HC_Q8, HEAD_MIX_MULTI, VERIFY_QDEDUP, Q4_OPT=0,
  DEQUANT_WIDE, GDN_CHUNKED, prefill 4096 getestet — **nicht** Draft-Vocab, PLE-IO, KV-FP8-Build, Spec-Cost-Adaptiv.
- Registry-Publishing-Weg: `sybil-skill/skills/inference-optimisation/references/publishing.md` (lokal vorhanden).

### 2.6 sybil-Skill
- **Keine Upstream-Änderung seit 16.11.** (`fda968e` = letzter Upstream-Commit); die zwei neuesten Commits
  (`8367b09`, `188d6fa` vom 05.12. 02:16Z) liegen nur lokal/auf Arbeits-Branches. Branch-Liste remote:
  `docs/publish-to-local-ai-registry`, `fix/natural-stop-benchmarks` — keine neuen Hebel.
- Übertragbare Evidenz aus `references/ceilingse.md`/`levers.md`:
  - **„Decode graphs are the first lever“** (Arc B70 14,4→28,4 tok/s) — bei uns laut Log **schon aktiv**
    (`strata generate: token graph hit path: 7895 resident experts, decided on the device`), kein Delta.
  - **„Prune the draft LM head's vocabulary“** ist dort als Spec-Hebel #1 geführt: B70/vLLM +27 % mit 512/1.940
    Blöcken; pruned 32K-Draft-Head „worth more than an extra draft“ (Ceiling-Beispiel Ornith-1.5-35B-A3B, gleiche
    40-Layer/256-Experten-top-8-Klasse). → stützt **H1** unabhängig von PR #7957.
  - **„The best draft length depends on concurrency and context“** / „sweep per workload“ — Runde 1 hat für unsere
    Last gesweept; K=2 bleibt.
  - **„Verify must use decode-style attention“**, **„Keep sampling on the GPU“** — bei uns erfüllt (Device-Accept).
  - **KV-Dtype-Trade** (FP8 halbiert Speicher, kostete auf einem FA-Kernel 39 vs 69–74 TFLOPS) → stützt H2 (FP8
    nicht mitkompilieren, wenn ungenutzt).
  - **Gotchas:** „A second engine on the same GPU … silently halves results“ (Queue-Lock beibehalten), „Agent
    restarts kill child processes“ (Benchmarks detachen) — Methodik, schon befolgt.

### 2.7 Hugging Face: neuer/besserer Drafter?
- **`unsloth/Qwen4-35B-A3B-GGUF` unverändert**: `lastModified 2026-12-04T05:25:36Z`, sha
  `85a51187d937d87d799be9a10fa30732ee31432c` (= unser gepinnter Stand). Kein neues MTP-/DFlash2-Artefakt.
- **`Qwen/Qwen4-35B-A3B` unverändert** (`lastModified 2026-12-04T04:11Z`).
- Heute neu auf HF: viele Community-Quants/„DFlash2“/„DFly2“-Repos (z. B. `RadixArk/Qwen4-35B-A3B-Dflash2`,
  `eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix`, `dymoo/Qwen4-35B-A3B-DFly2`, `prodbysimo/…-loom-r9700`).
  **Aber: kein für Strata nutzbarer besserer Drafter.** `docs/QWEN4_35B.md:314-320`: Der Qwen4-DFlash2-Checkpoint
  (395M, 5 GQA-Layer) lässt sich zwar mit `tools/dflash2_pack.py` packen (81 Tensoren, 539,4 MB), aber
  `Dflash2Drafter::load` **verweigert die Qwen4-Geometrie** (16 Heads / 2 KV / hidden 2048 gegen erwartete
  32/8/2560/rank 256): „Running it needs a second kernel instantiation (64 queries per K/V head, a 2048-byte log
  row), a port, not a flag.“ **DFly2** ist Hy4-Flash-spezifisch (`docs/DGX_SPARK_LINUX.md:185-187`) und bei uns nicht
  verfügbar. **Fazit: MTP bleibt der einzige gangbare Drafter; H1 (Draft-Head-Pruning) ist der Ersatz für einen
  „besseren Drafter“.**

---

## 3. Anwendbarkeit auf gfx906 / Q8_0 + MTP — Matrix

| Fund | Anwendbar? | Grund |
|---|---|---|
| #8089 `STRATA_KV_FP8` weglassen (H2) | **ja, heute** | unser Build hat die Zeile; nur int8-KV genutzt; gfx1100-Beleg +25 % |
| PR #7957 Draft-Vocab-Subset (H1) | **ja, heute** | Qwen4 q4_lite + gleiches 248k-Vokabular; generisches Programm kann `--mtp-draft-vocab`; mtp/rt hat keine Subset-Datei |
| `--ple-io ram/mmap` (H3) | **ja, Test** | Default `direct` = SSD-Random-Reads; Qwen4 = 16 PLE-Zeilen/Token (plus Drafts), Prefetch default an; 62 GB RAM reichen; gfx906-Community nutzt „PLE in RAM“ |
| `STRATA_SPEC_COST`/`_ADAPT_*` (H4) | **ja, Test** | opt-in auf Nicht-sm86/sm121; Env-only |
| `STRATA_VERIFY_ASYNC_LAUNCH=1` (H5) | **ja, Test** | opt-in auf gfx906; Env-only |
| `STRATA_GR_DOWN_RPW` (0.2.28) | **nein** | HC-Read läuft bei uns „staged“ (bf16), Q8-Fast-down nicht aktiv |
| `STRATA_Q4_OPT` für HIP (#8099-Item 3) | **schon aktiv** | `STRATA_ENABLE_CUDA=ON` + q4_lite-Geometrie ⇒ Define gesetzt |
| `STRATA_GU_NT512` (Q8-Experten 16 Warps) | **nein** | 128 Blöcke füllen 60 CUs; sm_86 ohne Gewinn laut Commit |
| q4lite-Programm-Commits (Graphs, batch, KV-keep, usage-swaps) | **nein** | betreffen `strata-q4-lite`-Binärprogramm, nicht unser `strata` |
| CUDA-PRs (#7817/#7865/#7816/#7916/#8038/#8028/#8088/#8097) | **nein** | CUDA-Pfade, sm_120/86; teils Multi-GPU |
| Qwen4-DFlash2-Drafter | **nein, heute** | Kernel-Geometrie-Port nötig (kein Flag), s. §2.7 |
| MTP spec 3–5, min-p-Sweep, HC_Q8, EXPERTDEC | **nein/erledigt** | Runde 1 bzw. Formate/Geometrie passen nicht |
| 0.2.28-Release / main-Rebase | **nein (heute)** | kein AMD-Engine-Paket, kein Decode-Commit für unseren Pfad |

---

## 4. Konkrete Test-Reihenfolge für heute (Vorschlag, ~45–60 min)
1. **Baseline + Timing-Profil** (5 min): 6 Natural-Stop-Proben mit `STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1`;
   notiere `decode timing`-Zeile (adapt wait/verify/commit/draft/adapt join/other).
2. **H3 PLE** (10 min): `--ple-io mmap`, dann `--ple-io ram`; dieselben 6 Proben. Wenn `other`/`draft` sinkt → behalten.
3. **H1 Draft-Vocab** (10 min): `draft_vocab_latin.bin` → `mtp/rt/draft_vocab.bin` (oder `--mtp-draft-vocab`);
   6 Proben; Acceptance im Log prüfen (Ziel ≥ 80 % für deutschen Text). Danach ggf. `draft_vocab_en.bin` für
   englischen Bench-Text.
4. **H4/H5 Env** (10 min): `STRATA_SPEC_COST=1`; `STRATA_VERIFY_ASYNC_LAUNCH=1`; je 6 Proben, Greedy-IDs vergleichen.
5. **H2 KV-FP8-Build** (20 min): cmake-Zeile raus, rebuild, gleiche 6 Proben wie Baseline; Vergleich 4K/32K.
   (Falls Zeit knapp: H2 ist der größte, aber teuerste Hebel — parallel zum Rest bauen lassen.)
6. Nur falls H2 baut und Bench-Zeit bleibt: `--vram-reserve-mib 256` als Kombination mit H2 (mehr Slots).

*Alle Vergleiche: verschränkt, Kontrolle doppelt (A/A), natürlicher Stop + Server-`usage`, Median ≥ 6.*

---

## 5. Quellen (URLs)
- Strata: compare f73230d…main https://api.github.com/repos/Niko1221/Strata/compare/f73230d...main
- Releases: https://github.com/Niko1221/Strata/releases/tag/v0.2.28 , …/v0.2.27
- Issues/PRs: #8089, #8099, #7788, #7787, #7966, #8107, #8110, #8104, #7893, #8088, #8097, #7957, #7817, #7865,
  #7816, #7916, #8038, #8028, #8017, #7995 (https://github.com/Niko1221/Strata/issues|pull/<n>)
- Code (lokal): `engine/cmake/strata_geometry.cmake:49-61`; `engine/src/program/generate.cpp:832,1255,3512` (PLE);
  `engine/src/core/mtp.cpp:940-1013`; `engine/src/kernels/cuda/fused_gr.cu:49-53,487-1618,2547` (HC/GPRPW);
  `engine/include/strata/core/q4_opt.hpp`; `terminal/data/settings-register.json` (SPEC_*, VERIFY_ASYNC_LAUNCH).
- Docs (lokal): `docs/QWEN4_35B.md:34-35,61-96,169-197,238-320`; `docs/DETAILS.md:369-403,390,1232,1238-1262,1584`;
  `docs/EXPERTDEC.md:5-8`; `docs/OLDER_GPUS.md:300-307`; `docs/AMD_HIP_PERFORMANCE.md`; `docs/INKLING_TURBO.md`;
  `docs/UNSLOTH_Q4.md:117-123`; `docs/LOOPED_ADAPTER.md`.
- Run-/Log-Beweise: `<data>/logs/strata-qwen4-q8-mtp2-128k.log` (draft head +7 MiB, PLE-Table,
  PLE-Probe 34k rows/s, HC staged, token graph hit path); `<data>/build-q4lite-906/CMakeCache.txt`
  (`STRATA_ENABLE_CUDA=ON`, `STRATA_GEOMETRY=q4_lite`); `~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q8_0.json`.
- Registry: https://github.com/sybil-solutions/local-ai-registry (Commits seit 04.12. 21:00Z: nur `8f8d8f47` B390);
  eigener Branch `recipe/mi50-qwen4-35b-a3b-strata-128k` @ `a029682` (PLAN.md/TheORY.md/ledger).
- HF: https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF (sha 85a51187, lastModified 04.12. 05:25Z);
  https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B.
- Skill: `<home>/Documents/deepseek-harness/default-workspace/qwen4-night/sybil-skill/skills/inference-optimisation/`
  (`references/levers.md`, `ceilings.md`, `gotchas.md`).
