# Lever-Mining Runde 2 — Strata 0.2.27 / gfx906 / q4_lite / Qwen4-35B-A3B

> **Nachtrag (05.12., 14:00):** Dieser Bericht ist eine statische Quelltext-Analyse von 11:29Z. Gemessen
> danach: `STRATA_GR_SPLIT`, `STRATA_VERIFY_DEVICE_HITS`, `STRATA_QFUSE`, `STRATA_FUSE_WAIT`,
> `STRATA_SMALL_UNR`, `STRATA_GFX906_ATTN_*`, `STRATA_SPEC_COST` lagen **alle im Rauschbereich (±2 %)**;
> `--mtp-hnorm stream` war −10 %, `--ple-io mmap/ram` −2 bis −2,5 %. Übernommen wurden nur Tuned-Build
> (`-march=native` + HIP-Inlining, +2,2 %), Draft-Vocab `en` (+1–1,5 %) und row-cache 8M/QFUSE. Siehe
> `round2/PLAN.md`.

**Quelle:** `/tmp/strata-027` (main `f73230d`, Engine `0.1.74.2`), read-only. **Nur statische Analyse**, keine GPU-Last,
kein Build. Zusätzlich ausgewertet (read-only): laufende Logs (`<data>/logs/`), Run-Config
(`~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q8_0-128k.json`), MTP-Runtime-Manifest
(`<data>/mtp/rt/dense.txt`).

**Kontext (verifiziert aus dem Startlog, nicht aus dem Quelltext):** Single MI50, `--expert-cache auto`,
`--prefill 2048`, `--kv int8`, `--spec 2`, `--spec-min-p 0.5`, `--vram-reserve-mib 512`, `--mtp …/rt`,
`--max-context 131072`. Engine meldet `GPU 0: compute capability 9.0`; PCIe-Probe **28.6 GB/s** → `pcie_frac 0.55`;
Expert-Cache 7895 Slots (128K) bzw. 8286 (32K), Policy `PROFILE`, **Trefferquote im Betrieb 93–99 %**,
Fenster `1,2,3,4,12` Tokens, Draft-Acceptance 5/5…8/9 (~87 %), 5 Pool-Worker auf 6 physischen Kernen.

---

## 0. Was in **unserem** Build überhaupt kompiliert/aktiv ist (Basis aller Aussagen unten)

| Fakt | Beleg | Konsequenz |
|---|---|---|
| `STRATA_HIP_GFX906=ON` ⇒ CMake erzwingt `STRATA_ENABLE_CUDA=ON`, verbietet `STRATA_ENABLE_HIP`; alle `.cu` werden per clang `-x hip` als **HIP** kompiliert (`__HIPCC__` **ist** definiert), CUDA-Namen kommen aus `platform/hip_compat` | `engine/CMakeLists.txt:101-107`, `engine/cmake/backends/hip.cmake:133-137`, Build-Rezept §3 | **`STRATA_USE_HIP` ist NICHT definiert.** Alle `#if defined(STRATA_USE_HIP)`-Zweige sind aus; alle `#if !defined(STRATA_USE_HIP)`-Zweige (CUDA-Codepfad) sind **an**. Alle `#if !defined(__HIPCC__)`-Zweige (CUDA-only-Kernel) sind **aus**. |
| Verify-/Batch-Fenster: `STRATA_WINDOW_MAX_T` = `auto` → **8** (weil `STRATA_ENABLE_HIP` aus ist; HIP hätte 16) | `engine/CMakeLists.txt:125,131-138`; `include/strata/kernels/window_limits.hpp:18-31` | `kWindowMaxT = 8`, **`kVerifyLongT = 16`** (weil Max==Narrow → 2×8, `verify_kernels.hpp:31`). Lookup-Fenster bis 16 sind möglich, `--spec` ist auf 8 gedeckelt. |
| Geometrie q4_lite setzt `STRATA_WITH_LOOP=1`, `STRATA_KV_FP8=1` und **`STRATA_Q4_OPT=1`** (weil CUDA an, HIP aus) | `engine/cmake/strata_geometry.cmake:36-51` (Z.49), `include/strata/core/q4_opt.hpp:1-22` | qwen4-opt-Codepfad ist drin; `q4_router_fast()` = 256 Experten/top-8 → **unser Modell**. `STRATA_Q4_OPT=0` (getestet) ist der A/B. |
| `STRATA_NATIVE_EXPERTS=ON`, `STRATA_OWN_CPU_QUANT=ON` | `engine/CMakeLists.txt:182,188` + Rezept | Native-Experten + Strata-Quant-Layer aktiv ⇒ **`--mtp-q4` ist überhaupt baubar** (`mtp.cpp:58-75`). |
| **`apply_nv_defaults()` läuft, tut aber nichts**: das Gerät meldet cc **9.0**, die Tabellen decken nur 6.0/7.0/7.2/8.6/8.9/12.0/12.1 ab | Aufruf `generate.cpp:4626-4652` (Guard `!#STRATA_USE_HIP && !#STRATA_GPU_METAL` — gfx906 ist **nicht** ausgeschlossen), Tabellen `core/nv_defaults.cpp:40-200`; Log: „compute capability 9.0“ | **Auf gfx906 greift keine einzige Arch-Tabelle.** Alles, was nur dort gesetzt wird (inkl. q4_lite-eigener Defaults `STRATA_QFUSE=1`, `STRATA_SMALL_UNR=3`, `nv_defaults.cpp:78-82`), ist bei uns **aus** und muss per Env gesetzt werden. |
| Umgekehrt sind gfx906-Defaults, die **im Code** stehen, aktiv: `route_window_on()`=ON (gfx906-exklusiv), `one_token_self_commit()`=ON, `sh_stream_on()`=ON (weil !USE_HIP), `MTP_SHARED_BRANCH`=ON, `adapt_mid`=ON | `core/verify.cpp:317-330,571-585,440-450`; `core/mtp.cpp:1393-1400`; `core/adapt_coverage_rules.hpp:21-27` | `STRATA_SH_STREAM` (getestet, neutral) ist der Off-Schalter eines bereits aktiven Defaults — kein Wunder, dass „an/aus“ wenig änderte. |
| hipBLASLt, rocBLAS-Lösungstabellen, WMMA-Auswahl, HIP-VMM existieren im gfx906-Build **nicht** | `strata_gpu_engine.cmake:500-509` (nur `if(STRATA_ENABLE_HIP)`), Rezept §4 (nur `libhipblas`/`libamdhip64` als NEEDED) | `STRATA_HIPBLASLT*`, `STRATA_ROCBLAS_TUNING`, `STRATA_HIP_VMM`, `STRATA_SELECT_WMMA` sind **tote** Namen hier. |

---

## 1. Priorisierte Kandidaten-Tabelle (nach erwartetem **Decode**-Nutzen)

Test-Aufwand: **E** = Env/Flag + Engine-Neustart (kein Rebuild) · **R** = Rebuild nötig · **S** = Setup-Artefakt
(Datei/Tool, kein Rebuild). „Aktiv?“ = im gfx906-Build kompiliert **und** im Codepfad erreichbar.

| # | Kandidat (Flag/Env) | Default in **unserem** Build | Datei:Zeile | Wirkung | Aktiv? | Aufwand | Erwartung | Risiko |
|---|---|---|---|---|---|---|---|---|
| 1 | **`STRATA_GR_SPLIT=1`** | **aus** | `kernels/cuda/fused_gr.cu:4400-4424` (`#if STRATA_HIP_GFX906`, Kommentar: „~3 % faster per verify window“) | gfx906-exklusiver HC-Read: latenzversteckte Norm/Up + **K-split down** + Finish; ersetzt 2 Kernel durch 3, kürzere Down-Projektion | ja (nur gfx906-Zweig) | E | **+3 %/Fenster** (upstream auf gfx906 gemessen, docs/AMD_HIP.md:617) | Ändert Bit-Reihenfolge der Summen → Verify-Fenster nicht mehr bitgleich zu T Einzel-Token-Aufrufen (kein Fehler, aber Greedy-Äquivalenz testet dann nicht mehr exakt); kein q8_1-Bild → Aufrufer quantisiert (1 Launch mehr) |
| 2 | **MTP-Draft-Vocab-Subset installieren** (`rt/draft_vocab.bin` oder `--mtp-draft-vocab FILE`) | **kein Subset vorhanden** → Draft rechnet über den **vollen 248 320-Token-Head** | `core/mtp.cpp:941-1013` (Warnung nur bei `--mtp-q4`), `dense.txt`: `output.weight q8_0 248320 2048 … 540344320` | Draft-Head-GEMV pro Draft-Schritt: **540 MB** → mit `en`-Subset (40 525 ids) ~88 MB, mit `--mtp-q4 head` zusätzlich Q4_0 → ~47 MB. Das ist der größte Posten im Draft-Schritt (Layer-Projektionen ~58 MB, Experten ~27 MB) | ja | S (Tool `terminal/tools/draft_vocab.py`, CPU-only) + E | **+4…7 %** Decode (Draft ~0,7–0,9 ms von ~12,2 ms/Token; 0,53 Drafts/Token) | **Token-IDs müssen zur Qwen4-Vocab passen.** Die mitgelieferten `terminal/data/draft_vocab_*.bin` sind für die ältere Qwen-Vocab gebaut (106 299 bzw. 40 525 ids). Falsche ids ⇒ Acceptance bricht ein (sofort an „drafts accepted x of y“ im Log erkennbar, reversibel) |
| 3 | **`STRATA_QFUSE=1`** | **aus** (nur sm_86-Tabelle setzt es, s. §0) | `core/verify.cpp:331-338`; Kernel `kernels/cuda/fused_gr.cu:262,475,661`, `verify_kernels.cu:327` | S26: der HC-Read schreibt das **q8_1-Abbild von `mixed`** selbst (ein Launch weniger pro Layer-Hälfte); laut `gr_parity` bitgleich | ja (HIP-kompiliert, aber auf wave64 ungemessen) | E | **+1…4 %** (40 Layer × 1–2 gesparte Launches); explizit als Teil des q4_lite-Fork-Stacks geführt, aber nur auf sm_86 validiert | Wave64-Atomik/Counter-Pfad; Fallback `STRATA_QFUSE_HC_LOCAL=0` (32-Spalten-Kernel ohne Counter-Tail) |
| 4 | **`--mtp-hnorm stream`** | `pooled` (`generate.cpp:1198`, Hilfe 1393) | `include/strata/core/mtp*.hpp`, `prefill/prefill.cpp:3192`; MTP-Manifest: `pre_fc_norm_hidden.weight f32 1 8192` (= 4 Ströme × 2048) | Normiert die 4 Hyper-Connection-Ströme **einzeln** (llama.cpp-`qwen4exp`-MTP-Graph) statt einer RMS über alle 4 | ja | E | **Acceptance ↑** (Korrektheits-Angleichung an die Referenz; unser Modell *ist* qwen4exp). Erwartung offen — **läuft bereits** (`logs/r2-hnorm-stream.log`, 11:24) | Drafts ändern sich → Tokenstrom ändert sich; keine Korrektheitsgefahr, nur andere Ausgabe |
| 5 | **`STRATA_VERIFY_DEVICE_HITS=1`** (oder `DEVICE_PLAN=1`) | **aus** (Arch-Tabellen setzen es nur für cc 12.x / >16 GiB) | `core/verify.cpp:1526-1545`; `include/strata/core/device_hits_plan.hpp:25` | Residency-/Hit-Plan wird **auf dem Gerät** gebaut statt pro Layer Host-Flags zu drehen („avoiding host flag spins“, **bitwise exact**) | ja | E | **+1…3 %** — genau die Klasse Kosten, die ein 1-Token-Fenster mit 15–18 ms dominiert (Host↔Device-Syncs), bei 40 Layern | Gering (bitgleich); nur solange Fenster nicht „always_publish“ |
| 6 | **`STRATA_GFX906_ATTN_QUERY_SWIZZLE=1`** (+ `…_REDUCE12=1`) | **aus** (opt-in) | `kernels/cuda/qsa_decode_attn.cu:1056-1090` (Batch-/Chunk-Pass), `1187-1200`, Geräte-Check `884-902` | gfx906-INT8-Attention mit Query-Swizzle (32-Lane-Reduktion bzw. 12er-Reduktion) — Kommentar: „Opt-in INT8 batched attention: **prefill, verification and MTP (including n_q=1)**“; greift bei `--kv int8` (= unser kv_mode 1) | ja, **nur** gfx906 | E (+ `…_TRACE=1` bestätigt „active=1“) | Unbekannt, plausibel **+1…3 %** (Attention der QSA-Layer über 32K/128K Zellen); einziger nie getesteter gfx906-Kernel-Pfad mit Decode-Relevanz | Wave64-Kernel, nie auf MI50 gelaufen; `kernel<0`-Pfad nur (Parity-Harness ausgenommen) |
| 7 | **`STRATA_FUSE_WAIT=1` bzw. `=2`** | **aus** (nur sm_75 default) | `core/verify.cpp:508-535` | Faltet die beiden Warte-Punkte des Fensters (Plan-Wait + CPU-Zeilen-Wait) | ja (CUDA-Zweig; `fuse_rows_on` nur bei =1) | E | **+0,6…1,4 %** (auf Turing gemessen), auf gfx906 ungemessen | `=2` (nur Plan-Wait) ist die sichere Variante; `=1` lässt jede Zeilenkopie über PCIe pollen (dort −1,5 %) |
| 8 | **`STRATA_SMALL_UNR=3`** | **aus** (nur cc 12.0) | `verify_kernels.cu:1283-1300` (Bit 1: GDN a/b), `native_bf16.cu:378-385` (Bit 0: router-förmiger bf16-Read) | konstante Trip-Counts statt datenabhängiger Schleifen in 1-Token-GEMVs (Router-Projektion, GDN a/b) | ja (Env wird vor dem Arch-Zweig gelesen) | E | **+0,5…2 %**; Hash-Harness `kernels/mmvf_unr_hash.cpp` prüft Bitgleichheit | Gering |
| 9 | **`--lookup-max-t 16`** / `--lookup-sizes` / `--lookup-chain K` | `lookup_max_t` → **12**; Sizes `MTP+1,MTP+2,12`; `lookup_chain=0` | `generate.cpp:1186-1194`, Default-Regel `include/strata/core/lookup_default.hpp:25-30`, Auflösung `generate.cpp:5258-5300`; Log: „window sizes 1,2,3,4,12“ | Prompt-Lookup-Fenster bis 16 (kVerifyLongT) statt 12, zusätzliche Graph-Größen, `--lookup-chain` hängt Lookup-Drafts an MTP-Drafts | ja | E | **0…+5 %**, stark prompt-abhängig (Edits/Wiederholungen); bei normaler Prosa ~0; +20–35 MiB VRAM pro Fenstergröße | Mehr Graphs/VRAM; `STRATA_GDN_SPLIT=1` + Lookup >8 kollidiert (`generate.cpp:5272-5297`) |
| 10 | **`STRATA_ROUTE_TAIL_SKIP=7`** (+ `STRATA_ROUTE_TAIL_RENORM=1`) | **aus** (`tail_skip_default.hpp:9`: `kTailSkipUnsetRank=0`) | `core/expert_source.cpp:5484-5496,5574-5594,5650`; Warnung `generate.cpp:15457-15464` | Ein **nicht residenter** Experte, den jedes Token des Fensters nur auf Rang ≥7 routet, wird weder kopiert noch gerechnet (Beitrag 0, ohne Renorm) | ja (Single-GPU, keine Peer-Karte) | E | **≤1–2 %** hier — die Doku nennt ×1,24–1,29 auf einer **VRAM-knappen** RTX; unsere Trefferquote ist 93–99 %, also sind nur ~0,1–6 % der 320 Routings/Token überhaupt „miss“ | Ändert Ausgabe (KL 0,0126); `…_RENORM=1` mildert das; nur mit `--pcie-frac 0`/`STRATA_VERIFY_DEVICE_HITS` sauber kombiniert |
| 11 | **`--pcie-frac`-Sweep** (0.35/0.55/0.8/1.0) + `STRATA_PCIE_MIN1=1` | `-1` → **0.55** (Native-Pack; Log bestätigt Probe 28,6 GB/s) | `generate.cpp:1056,2955-2965,5780-5790`; `expert_source.cpp:5621` (MIN1) | Anteil der Misses, den die GPU über PCIe holt (Rest CPU-Pool); MIN1 erzwingt ≥1 PCIe-Hole bei 2+ Misses | ja | E | **0…+1 %** (bei 0,1–6 % Misses); MIN1 der billigere Einzeltest | Balance-Flag `STRATA_PCIE_BALANCE=1` **nicht** nehmen (in keiner Tabelle, „changes bits/hangs“) |
| 12 | **`--adapt-every 0`** bzw. `--adapt-async 1` / `--adapt-swaps 32` | `adapt_every=4`, `adapt_swaps=96`, `adapt_async=0` (**blockierend**) | `generate.cpp:1062,1099-1116,4229-4232,4405`; `core/adapt_async_default.hpp:37` | Die adaptive Tier kopiert alle 4 Verifizier-Runden bis zu 96 Experten-Blobs (Q8_0 3,34 MB ⇒ ~320 MB!) – mit `--adapt-async 1` zwischen den Fenstern statt blockierend; `--adapt-every 0` friert die Profil-Residenz ein | ja | E | **0…+1 %**, wirkt v. a. auf Latenz-Jitter; `--adapt-every 0` ist der Test, ob die Tier überhaupt stört | Bei 0 verliert man Anpassung an den Text (Profil-Residenz bleibt); `adapt_async` nicht bit-exakt |
| 13 | **`--prefill 8192` / `--prefill auto` / `STRATA_PREFILL_CPU_SHARE(=_MAX)`** | `prefill_chunk=0`, `auto_max=8192`; CPU-Share-Limit 3072 | `generate.cpp:987-1000,4170-4190`; `prefill/prefill.cpp:739-748`; Auto-Share für gfx906 **hart aus** (`prefill.cpp:504-509`) | Größere Prompt-Chunks (weniger Experten-Streaming pro Token); Auto-Share/`_MAX` heben das 3072-Limit | ja | E | **Prefill +**, Decode 0 | Größerer Chunk leiht mehr Cache-Slots (Log: 2048 → 591 Slots/1,84 GiB; 8192 ≈ 4×) → während des Prompts weniger residente Experten, danach refill; bei 128K-KV ggf. knapp |
| 14 | **`STRATA_HC_SPLIT=1` / `=0`** | unset = „was der Check akzeptiert“ → Log: **staged** (cp.async) | `kernels/cuda/fused_gr.cu:1934-1941,4976-4990` | Ältere HC-Read-Varianten (split bzw. plain) erzwingen | ja | E | **0** (nur Diagnose – der Check hat schon die beste gewählt) | keine |
| 15 | **`-DSTRATA_WINDOW_MAX_T=16`** | **8** (s. §0) | `engine/CMakeLists.txt:125,131-138` | Fenster bis 16 Zeilen ⇒ `--spec` bis 16 statt 8; mehr Kernel-Instanzen | Rebuild | R | **0…?** Nur wenn wir Fenster >8 fahren (heute max. 12 via Lookup, das geht schon über kVerifyLongT). Für 1-Token-Decode **kein** Effekt | +VRAM für breite Kernel; `--spec`-Acceptance fällt ohnehin schnell |
| 16 | **`--batch N` / `--batch-groups` / `--batch-mtp`** | `batch=0`, `groups=1`, `batch_mtp=false` | `generate.cpp:1036-1042,4416-4425`; `docs/AMD_HIP.md:624` | Mehrere Slots je Fenster | ja | E | **0** für einen interaktiven Nutzer (Doku: „`--batch` did not help a single interactive user“); `--batch-mtp` braucht `--batch`+`--mtp`+`--spec` | Layout-/Graph-Varianz, mehr VRAM |
| 17 | `STRATA_L3_PF=1` | aus (Auto nur ≤13 GiB VRAM **und** ≥8 Worker, `low_vram_rules.hpp:134-140`) | `generate.cpp:10880-10905` | Worker lesen die nächste Schicht' unwahrscheinliche Experten vor | ja, aber Auto-Bedingung hier nie erfüllt | E | **0…+1 %** (32 GB, 93–99 % Treffer) | Belegt Worker-Caches, kann Pool verlangsamen |
| 18 | `--expert-cache-per-layer` | **false** | `generate.cpp:929` (Kommentar 919-929: global 2,97 % vs. 21,4 %/64er) | Per-Layer-Admission statt globalem Zähler | ja | E | **0** — wir fahren `PROFILE` ohne Eviction (Log), das Problem existiert hier nicht | keins, aber sinnlos |

---

## 2. Tot / im gfx906-Build **nicht** kompiliert (bitte nicht testen — Zeitfalle)

| Name | Warum tot | Beleg |
|---|---|---|
| `STRATA_MEGAKERNEL` | nur `#if STRATA_USE_HIP && !STRATA_HIP_GFX906` | `core/verify.cpp:395-405` |
| `STRATA_GRAPH_PRIO` | Funktion gibt für `STRATA_HIP_GFX906` **hart false** | `core/verify.cpp:255-265` |
| `STRATA_DF_PDL` | `pdl_supported()` → `#if defined(__HIPCC__) … return false` (unser Build ist `-x hip`) | `kernels/cuda/verify_kernels.cu:2506-2509` |
| `STRATA_FUSE_HITS`, `STRATA_FUSE_CONVAB` | CUDA-Zweig gibt `false` zurück (nur HIP) | `core/verify.cpp:543-570` |
| `STRATA_FUSE_DECODE` | nur im Experimental-Build `STRATA_EXPERIMENTAL_SM60` kompiliert | `include/strata/kernels/fuse_decode.hpp:1-13` |
| `STRATA_GR_UP75`, `STRATA_GR_DOWN_TG`, `STRATA_GR_DOWN_MAX4`-Umfeld | `up75_on()`/`down_tg()` → `#if __HIPCC__ return false` (Kernel CUDA-only) | `fused_gr.cu:1564-1600` |
| `STRATA_Q80_ROWS1`, `STRATA_B6_MMVQ_ROWS`, `STRATA_NO_MMVQ_ROWS2` | `dev_class()` = 0 für gfx906 (nur gfx12 / sm_86 / sm_120) | `kernels/cuda/native_mmvq.cu:1366-1406` |
| `STRATA_MULTI_BLOCK_ARGMAX`, `STRATA_ARGMAX_ROWS(_SM70)` | `multi_block_head_ops()`/`argmax_rows_wanted()` → `#if STRATA_HIP_GFX906 return false` (compile-seitig) | `kernels/cuda/verify_kernels.cu:1106-1135,1137-1170` |
| `STRATA_ATTN_V3`, `STRATA_ATTN_PRE75`-Kernel | `#if !defined(__HIPCC__)` (CUDA-only) | `qsa_decode_attn.cu:1116-1125` |
| `STRATA_HIPBLASLT*`, `STRATA_ROCBLAS_TUNING*`, `STRATA_HIP_VMM`, `STRATA_SELECT_WMMA`/`STRATA_HIP_WMMA` | nur wave32-HIP-Backend bzw. gfx12-Arch-Gate; im gfx906-Build nicht kompiliert/gelinkt | `strata_gpu_engine.cmake:500-509`, `qsa_prompt_attn.cu:2259-2304`, Rezept §4 |
| `STRATA_EXP_MODE=2`, `STRATA_MMVQ_WAVE=0`, `STRATA_ROUTE_PER_TOKEN=1`, `STRATA_GR_FAST=0` | laut AMD-Tabelle „restore the CUDA layout“ = **Rückschritt**; Defaults sind schon gfx906-optimiert | `docs/AMD_HIP.md:608-619` |
| `STRATA_POOL_WORKERS`, `--cpu-threads`, `--spec-adaptive` | **existieren nicht** (0 Treffer im Parser); Pool-Größe = `--pool-workers`/`STRATA_POOL_CORES`/`--aux-cpus`/`--host-core` | `generate.cpp:871,4861,4910`; `grep -c` = 0 |
| `STRATA_COALESCE_PREFILL` | kein Engine-Env; nur serverseitiger Research-Kommentar (BCO) | `generate.cpp:17395` |
| `STRATA_INK_TAIL_SKIP`, `STRATA_Q4_TAIL_SKIP` | `_INK_*` = Inkling2-Backend; `STRATA_Q4_TAIL_SKIP` existiert nicht. Das Qwen4-Äquivalent ist **`STRATA_ROUTE_TAIL_SKIP`** (s. #10) | `grep -rln` |

---

## 3. Die sieben angefragten Bereiche im Detail

### 3.1 MTP / Spekulation (Engine-CLI `engine/src/program/generate.cpp`)

Hilfetext: `1380-1414`; Parser: `4297-4310`; Defaults im `struct Options`: `generate.cpp:1029-1101,1180-1201`.
**Wichtig:** `--spec` ist nicht das, was am Ende läuft — die Default-Kette hebt es an:

1. `suffix_draft=3` (ON, `1180`) und `spec>=2` ⇒ `mtp_max_t = spec`, `spec = min(spec+2, 8)` (`5252-5257`).
2. `lookup_max_t` unset ⇒ in **unserem** 8-Zeilen-Build, `--serve`, 1 GPU, kein `--batch`/Split/DFlash2/Chain:
   **12** (`5261-5270`, `lookup_default.hpp:25-30`), dann `spec = max(spec, min(12,16))` (`5299-5303`).
3. Fenster-Größen im Log bestätigt: `1,2,3,4,12` — MTP draftet bis `mtp_max_t` (=2), die Größen 3/4 kommen vom
   Suffix-Drafter, 12 vom Lookup. D. h. **die MTP-Tests 2/3/4/5 haben nur die MTP-Draft-Breite variiert**,
   die Lookup-Fenster blieben bei 12.

| Flag/Env | Default hier | Beleg | Wirkung | Für qwen4exp/q4_lite? |
|---|---|---|---|---|
| `--mtp-hnorm pooled\|stream` | `pooled` | `1198`, Hilfe `1393` | 1 RMS über 4 HC-Ströme vs. pro Strom; `stream` = llama.cpp-`qwen4exp`-Graph | **ja** — unser MTP-Manifest hat `pre_fc_norm_hidden 1×8192` (4×2048) |
| `--mtp-q4 all\|proj\|head` | `""` aus | `1199-1201`, `mtp.cpp:58-75,946-1013` | Draft-Projektionen bzw. Draft-Head als Q4_0-Kopien (weniger Bytes/Draft-Schritt); `head/all` **brauchen** ein Subset | nur `proj` ohne Subset möglich; `head` erst nach `draft_vocab.bin` |
| `--mtp-draft-vocab FILE` | `<mtp>/draft_vocab.bin` (fehlt!) | `1203-1205`, `mtp.cpp:940-1013` | Draft-Head über Token-Subset | ja, aber ids müssen zur 248k-Vocab passen |
| `--suffix-draft N` | **3 (ON)** | `1180` | Prompt-Lookup-Drafts bei Wiederholungen | ja, aktiv |
| `--lookup-chain K` / `--lookup-chain-min M` | `0` / `3` | `1183-1187`, Hilfe `1390-1392` | Lookup-Drafts **hinter** die MTP-Drafts hängen (Fenster ≤8) | ja, **nie getestet** |
| `--lookup-max-t N` / `--lookup-sizes` | `-1`→12 / `""` | `1188-1194` | s. o. | ja |
| `--mtp-max-t N` | `0` (= `--spec`) | `1182` | Deckelt die MTP-Fenster, während Lookup weiter darf | ja |
| `--spec-adaptive` | **existiert nicht** | `grep -c`=0 | — | — |
| `STRATA_SPEC_ADAPT_EVERY` / `_WARM` | **0 / 0** ⇒ aus | `generate.cpp:5330-5338` | häufigere Tier-Swaps in den ersten Runden eines Spekulationslaufs | ja (nur wenn `--adapt-every` nicht gesetzt) |
| `STRATA_SPEC_FIXED=1` (+`_TABLE`) | aus (wird nur bei `--deterministic` automatisch gesetzt, `3949-3956`) | `spec/draft_policy.cpp:33-45` | feste Fenster-Kostentabelle statt Live-Messung → deterministischere Fensterwahl | ja |
| `--spec-follow PATH`, `--spec-oracle` | aus | `4221-4223`, Hilfe `1449-1456` | **nur Benchmark/Tracer** (Teacher-Forced) | ja, aber kein Speed-Hebel |
| `--batch-mtp` | false | `1042`, Validierung `4416-4425` | 1 MTP-Vorschlag pro Batch-Slot | nein (braucht `--batch`) |
| `STRATA_MTP_SHARED_BRANCH` | **ON** (CUDA-Zweig, `#if STRATA_USE_HIP` würde false liefern) | `mtp.cpp:1393-1400` | Shared Expert auf eigenem Stream | ja, Test `=0` wäre der A/B (auf HIP-Karten ist es aus, weil Cross-Stream-Events teurer sind — auf wave64 plausibel auch) |
| `STRATA_MTP_PRIORITY` / `_HIP_PRIO` | PRIORITY nur bei `--pipeline-windows 2`; **HIP_PRIO nicht kompiliert** (`STRATA_USE_HIP && !GFX906`) | `mtp.cpp:618-660` | Draft-Stream-Priorität | PRIORITY hier wirkungslos (kein `force_on_`) |
| `STRATA_MTP_SIDE_STREAM` | HIP-Zweig only → **nicht kompiliert** | `mtp.cpp:661-680` | | nein |
| `STRATA_MTP_PROFILE=1`, `STRATA_DRAFT_TIMING=1` | aus | `mtp.cpp:1019-1038`, `1840-…` | **Messtools**: Stempel je Draft-Stage bzw. Draft-Runden-/Schritt-GPU-Zeit + Host-Lücken | **ja — zuerst einschalten**, um #2/#3/#4 zu bewerten |
| `STRATA_MTP_FULL_HEAD=1` | aus | `mtp.cpp:694-697` | Diagnose: volle Vocab erzwingen | (derzeit ohnehin der Fall) |

Tail-Skip-Äquivalent für Qwen4: **`STRATA_ROUTE_TAIL_SKIP`** (Rank 1–9, default 0/aus,
`include/strata/core/tail_skip_default.hpp:9-20`), plus `STRATA_ROUTE_TAIL_RENORM=1`; `STRATA_ROUTE_DUMP=FILE`
schreibt die Routing-/Miss-Daten je Layer-Fenster (`expert_source.cpp:5607-5620`) — damit lässt sich **vorab**
ausrechnen, wie viel ein Tail-Skip bei *unserem* Text überhaupt bringen kann.

### 3.2 Experten-Tiering / CPU-Pool

| Flag/Env | Default hier | Beleg |
|---|---|---|
| `--pool-workers N` (kein `--cpu-threads`, kein `STRATA_POOL_WORKERS`) | 0 → „alle physischen Kerne minus Host“ = **5 hier** | `generate.cpp:871`; Log: „5 workers by default (6 physical cores, 12 logical)“ |
| `--pool-cores LIST` / `STRATA_POOL_CORES` | leer (opt-in) | `4861,4910` |
| `--aux-cpus off\|auto\|LIST` / `STRATA_AUX_CPUS`, `--host-core` / `STRATA_HOST_CORE` | auto/off; `first` | Log: „aux cpus … off at start; a request's aux_cpus=1 turns it on“ |
| `--pool-tasks`, `--pool-affinity`, `--pool-affinity measure`, `STRATA_POOL_STATIC`, `STRATA_POOL_SPIN_US` | 0/All/false/aus/test-knob | `872-878`, `10884`, `kernels/cpu/pool.cpp:870` |
| `--pcie-frac F` / `STRATA_PCIE_FRAC_DEFAULT` | `-1` → **0.55** (Native-Pack) | `1056`, `2955-2965`, `5780-5790`; Log: „PCIe probe: 28.6 GB/s → pcie_frac 0.55 (default)“ |
| `STRATA_PCIE_MIN1=1`, `STRATA_PCIE_BALANCE=1` | aus | `expert_source.cpp:5621`, `generate.cpp:5839` |
| `--resident-budget-gib N` / `--resident-experts` / `--resident-cpu-experts` / `--ram-keep-gib` | 0/aus/aus/0 | `886-908`, `generate.cpp` Optionen |
| `--mmap-experts` / `STRATA_ARENA_MMAP` | aus | `889`, `611,3873` |
| `--ssd-experts` / `--ram-experts-gb 0` | aus | `909` |
| `--expert-cache auto\|N` | 0 = aus, **Config nutzt `auto`** (8286/7895 Slots) | `918`; Log |
| `--expert-cache-per-layer` | false | `929` (Kommentar: global 2,97 % vs. 21,4 % bei 8/Layer) |
| `STRATA_ADAPT_ASYNC` / `--adapt-async` | 0 = blockierend | `adapt_async_default.hpp:37`, `1062-1073` |
| `STRATA_ADAPT_FETCH` (1/2) | **0** | `generate.cpp:2399-2406` |
| `STRATA_ADAPT_OVERLAP` | **0** (überall opt-in) | `2328-2352` |
| `STRATA_ADAPT_MID` | **ON** (weil `!STRATA_USE_HIP`) | `adapt_coverage_rules.hpp:21-27` |
| `STRATA_ADAPT_LAG` | **1** (sm_70/sm_86-Tabellen setzen 2) | `2306` |
| `STRATA_ADAPT_NOWAIT`, `STRATA_ADAPT_EVICT_SYNC` | 0 / an | `2296`, `2410` |
| `STRATA_ARENA_PIN_GIB` | unset (kein Cap) | `core/pinned.cu:614-625`; Log: „cudaHostRegister PORTABLE ok“ |
| `STRATA_ARENA_RELEASE` | Releases an (nur `=0` behält) | `generate.cpp:11418` |
| `STRATA_ARENA_THP`, `STRATA_NO_ARENA_THP`, `STRATA_ARENA_FALLBACK_RESIDENT` | aus / – / an | Log; `8971` |
| `STRATA_CACHE_PIN_FRAC` | opt-in seit 0.2.21 | `15501` |
| `STRATA_L3_PF` / `_TOP` | Auto nur ≤13 GiB **und** ≥8 Worker ⇒ hier aus | `low_vram_rules.hpp:134-140` |

**Einordnung:** Das Tiering ist **nicht** der Hebel. Log: 93–99 % Trefferquote, „0–5 more read by the GPU over PCIe“
von 320–41 000 Routings, 1–6 % nur beim kalten ersten Request. Bei 8 Experten × 40 Layern = 320 Routings/Token sind
das <0,1–6 % Fremdarbeit. Selbst ein perfekter Tail-Skip kann daraus nur ≤1–2 % Decode machen.
Der einzige messbare Posten dieser Gruppe ist **`STRATA_GR_SPLIT=1`** (Tabelle #1, HC-Read, kein Experten-Thema)
und ggf. `STRATA_VERIFY_DEVICE_HITS=1` (Host-Spins, Tabelle #5).

### 3.3 Fenster-/Graph-/Batch-Overhead (unser Hauptproblem)

* **Fenstergröße ist Build-Zeit:** `STRATA_WINDOW_MAX_T` `auto` → **8** im gfx906-Build (`CMakeLists.txt:125,131-138`),
  `kWindowMaxT=8`, `kVerifyLongT=16` (`window_limits.hpp:18-31`, `verify_kernels.hpp:31`). Kein Runtime-Schalter.
* **Fusionen/Launches** (alle Env, alle im gfx906-Build kompiliert): `STRATA_QFUSE` (#3), `STRATA_FUSE_WAIT` (#7),
  `STRATA_SMALL_UNR` (#8), `STRATA_HC_SPLIT` (#14), `STRATA_GR_SPLIT` (#1), `STRATA_GR_FAST` (Default an für gfx906,
  `fused_gr.cu`), `STRATA_SIDE_MIXER` (Default 0 außer sm120; `=2` würde die Mixer-Arbeit auf Branch-Streams legen —
  im CUDA-Zweig vorhanden, `verify.cpp:270-305`; auf einer Karte mit wave64 plausibel **negativ**, wie `SH_STREAM`).
* **Verify-Schalter** (Env, kein CLI-Flag): `STRATA_VERIFY_ALL_RESIDENT` (standardmäßig **an**, greift nur wenn
  *alle* Experten resident sind — hier nie), `STRATA_VERIFY_DEVICE_HITS`/`_DEVICE_PLAN` (#5, **bitgleich**),
  `STRATA_VERIFY_QDEDUP` (getestet), `STRATA_VERIFY_PROFILE` (haben wir), `STRATA_VERIFY_ASYNC_LAUNCH`
  (`verify.cpp:4548`), `STRATA_VERIFY_COHERENT` (`358`, HIP-Host-Alloc kohärent), `STRATA_VERIFY_COMPLEMENT`
  (`10239`), `STRATA_VERIFY_NODES` (Graph-Dump), `STRATA_VERIFY_ARENA` (Test).
* **Graph:** `--no-token-graph` (A/B: zwei Graphs/Layer statt einem/Token, `1143`), `STRATA_SNAPSHOT_FULL_CAPTURE`
  (nur Conversation-Snapshot), `STRATA_GRAPH_PRIO`/**tot** (§2), `STRATA_MEGAKERNEL`/**tot** (§2).
* `--batch` / `--batch-groups` / `STRATA_BATCH_DECODE_SHARE` (Default 0.5, nur zwischen Prompt-Chunks bei `--batch`):
  für einen interaktiven Nutzer laut Doku wirkungslos (`docs/AMD_HIP.md:624`).
* `STRATA_PIPELINE_*` / `--pipeline-windows`: **Layer-Split (≥2 GPUs)**, für eine MI50 nicht anwendbar
  (`docs/AMD_HIP.md:621-634`: +36 % auf 2×MI50, nicht Single-Card).
* `STRATA_HEAD_MIX_MULTI`, `STRATA_MULTI_BLOCK_ARGMAX`: bereits getestet; letzteres ist auf gfx906 **compile-seitig
  aus** (§2) — der Test konnte also gar nichts zeigen.

### 3.4 gfx906-spezifische Pfade (`#if defined(STRATA_HIP_GFX906)`)

Decode/Prefill-relevant (nicht Build-only):

| Datei:Zeile | Inhalt | per Env schaltbar? |
|---|---|---|
| `kernels/cuda/qsa_decode_attn.cu:1056-1090` | Query-Swizzle-INT8-Attention im Batch-/Chunk-Pass (Prefill **+ Verify + MTP**, „including n_q=1“) | **ja**: `STRATA_GFX906_ATTN_QUERY_SWIZZLE=1`, `_REDUCE12=1`, `_TRACE=1` (Tabelle #6) |
| `kernels/cuda/qsa_decode_attn.cu:1187-1200` | derselbe Kernel als `pre75`-Ersatz im Chunk-Pfad | dito |
| `kernels/cuda/verify_kernels.cu:1106,1137` | `multi_block_head_ops()` / `argmax_rows_wanted()` = **false** (wave64-Fallback) | nein (compile) |
| `kernels/cuda/verify_kernels.cu:1415,2456` | `wall_clock64()*40` — gfx906-Wall-Clock 25 MHz für GPU-Stempel | nein |
| `kernels/cuda/router_top10.cu:190-264,426-461` | Register-Argmax-Router (eine Wavefront) | nein; `STRATA_ROUTE_PER_TOKEN=1` wäre der (schlechtere) CUDA-Layout-Rückschritt |
| `kernels/cuda/fused_gr.cu:4400-4424` | **HC-Read mit K-split down** (+3 %/Fenster) | **ja**: `STRATA_GR_SPLIT=1` (Tabelle #1) |
| `kernels/cuda/fused_gr.cu` (`gr_fast`) | gfx906-Norm/Up latenzversteckt | `STRATA_GR_FAST=0` = Rückschritt (Doku) |
| `prefill/wmma_gemm.cu:27,64,…` | WMMA-Pfad für gfx906 ausgeblendet (kein WMMA auf Vega) | nein |
| `prefill/moe_fused.cu:656`, `moe_fused_iq.cu:2888` | gfx906-Expertenpfade | nur Indexpfad (IQ) — für Q8_0/Q4_K_XL irrelevant (Doku + Report) |
| `program/generate.cpp:4800-4812` | Arch-Guard: warnt, wenn die Binary auf einer Nicht-gfx906-Karte läuft | nein |
| `program/generate.cpp:317-330` (`verify.cpp`) | `route_window_on()` **default ON nur auf gfx906** (Router-Paar/Layer statt/Token) | `STRATA_ROUTE_WIN=0` schaltet ab (nur A/B; Default ist der gfx906-Vorteil) |

`docs/AMD_HIP.md:608-619` („What differs from the CUDA build“) listet genau die Rückschalt-Schalter
(`STRATA_EXP_MODE=2`, `STRATA_MMVQ_WAVE=0`, `STRATA_ROUTE_PER_TOKEN=1`, `STRATA_GR_FAST=0`, `STRATA_GR_SPLIT=1`):
die ersten vier stellen das **langsamere** CUDA-Layout wieder her, nur **`STRATA_GR_SPLIT=1` ist ein echter
Geschwindigkeits-Hebel** (+3 %/Fenster) und deshalb in Tabelle #1.

### 3.5 Sampling / Decode-Pfad

* `--greedy` ist der Default (`generate.cpp:775`), `--seed` setzt `greedy=false` (`4051-4052`).
* `top_k=20`, `top_p=0.95`, `temperature=1.0` sind nur die Defaults, wenn nicht greedy.
* Server: pro Request `s.greedy = req_temperature <= 0.0f` (`19545-19548`, `22120`) — unser Bench (temp 0) läuft
  also **greedy über den Argmax-Pfad**: kein Top-k/Top-p-Overhead. Bei temp>0 kostet das Sampled-Path ein paar
  µs/Kernel (`kernels/cuda/sampler.cu:1138-1139`: `STRATA_OLD_SAMPLER` / `STRATA_SAMPLER_ONE_BLOCK` als A/B).
* `STRATA_PENALTY_PROMPT` (`20070`) zählt Penalty-Historie auch über den Prompt — nur bei gesetzten Penalties relevant.
* Sinnvoll nur als **Diagnose**: `STRATA_DECODE_TIMING` (haben wir), `STRATA_VERIFY_PROFILE`,
  `STRATA_MTP_PROFILE`, `STRATA_DRAFT_TIMING`, `STRATA_COMMIT_TIMING`, `STRATA_P4_TIMING`.

### 3.6 Prefill

`--prefill N` (`generate.cpp:4170-4190`), Default `prefill_chunk=0`; `--prefill auto` mit
`prefill_auto_max=8192` (`995`), `auto:16384/32768` bzw. `STRATA_PREFILL_AUTO_MAX` heben die Decke (`4170-4180`);
Windows-HIP-Cap betrifft uns nicht. `STRATA_PREFILL_CPU_SHARE` (nur bei `--deterministic` auf 0 gezwungen, `3936`),
`STRATA_PREFILL_CPU_SHARE_MAX` = **3072** (`prefill.cpp:739-748`), `STRATA_PREFILL_CPU_SHARE_AUTO` ist für
`STRATA_HIP_GFX906` **hart aus** (`prefill.cpp:504-509`), `STRATA_PREFILL_PIPE` = Layer-Split,
`STRATA_PREFILL_TIMING` (Diagnose). `STRATA_COALESCE_PREFILL` gibt es im Engine **nicht**.
Log zeigt: „prompt kernels: every chunk runs 40 of 40 layers on the int8 kernels“, „borrows 591 CUDA0 cache slots
(1.84 GiB)“ bei 2048 → 8192 bräuchte ~4× Leihe (≈7,4 GiB), was bei 128K-KV knapp werden kann.

### 3.7 Build-Zeit-Optionen

| Option | Default | Im gfx906-Build? | Decode-Relevanz |
|---|---|---|---|
| `STRATA_Q6K_EXPERTS` | **ON** | ja | nur Q6_K-Gate/Up (UD-Q6_K_XL / Q5_K_XL-Layer 2) → für Q8_0/Q4_K_XL **irrelevant** |
| `STRATA_Q4_OPT` | **ON** (q4_lite + !HIP) | ja | qwen4-opt-Codepfad; `STRATA_Q4_OPT=0` = A/B (getestet, neutral/schlechter) |
| `STRATA_NATIVE_EXPERTS`, `STRATA_OWN_CPU_QUANT` | ON/ON | ja | nötig für `--mtp-q4` |
| `STRATA_AMD_COMMUNITY_TUNING` | ON | ja, aber | nur gfx1010-SDWA + gfx1030-rocBLAS-Tabelle → **gfx906 irrelevant** |
| `STRATA_BUILD_SPLIT` | OFF | nein | eigenes Target `strata-split` (2–4 Karten), irrelevant |
| `STRATA_WINDOW_MAX_T` | `auto`→**8** | ja | Rebuild auf 16 wäre möglich, bringt für 1-Token-Decode nichts (Tabelle #15) |
| `STRATA_HIP_WMMA*`, `STRATA_SELECT_WMMA`, `STRATA_PF_WMMA` | – | **nein** | gfx906 hat kein WMMA; Auswahl nur gfx12 |
| hipBLASLt / rocBLAS-Tuning-Tabelle | – | **nein** (nur wave32-Backend) | Dense-GEMMs laufen über den `CUDA::cublas`→`roc::hipblas`-Alias (rocBLAS), ohne eigene Tabelle |
| `STRATA_HIP_VMM` | – | **nein** (Recipe) | elastisches Tier/KV-Grow nicht verfügbar |

---

## 4. Empfohlene Reihenfolge (alle ohne Rebuild, je 1 Neustart + 1 Messreihe)

1. **Diagnose zuerst** (kostet nichts, macht alle weiteren Entscheidungen belegbar):
   `STRATA_MTP_PROFILE=1 STRATA_DRAFT_TIMING=1` → wie viel von 12,2 ms ist Draft-Runde, wie viel davon Head?
   `STRATA_GR_SPLIT=1` nebenher, weil es der einzige *upstream auf gfx906 gemessene* Decode-Hebel ist (+3 %).
2. **`STRATA_GR_SPLIT=1`** (A/B, 3 Läufe) — Tabelle #1.
3. **Draft-Vocab-Subset** (Tabelle #2): `draft_vocab_en.bin` nach `rt/draft_vocab.bin` kopieren, Startlog auf
   „draft head over N tokens“ prüfen und **Acceptance** („drafts accepted x of y“) gegen Baseline vergleichen.
   Fällt die Acceptance ⇒ ids passen nicht zur Qwen4-Vocab ⇒ Datei wieder entfernen (Sofort-Rollback).
   Bei Erfolg: `--mtp-q4 head` hinterher (dann zusätzlich Q4_0-Head).
4. **`STRATA_QFUSE=1`** (#3) und **`STRATA_VERIFY_DEVICE_HITS=1`** (#5) — beide bitgleich, also gefahrlos A/B-bar.
5. **`--mtp-hnorm stream`** (läuft schon) und `--lookup-max-t 16`/`--lookup-chain 2` (#4/#9).
6. **`STRATA_GFX906_ATTN_QUERY_SWIZZLE=1`** (+ `_REDUCE12=1`, `_TRACE=1` zum Verifizieren) (#6).
7. Erst danach die Feinarbeit: `STRATA_FUSE_WAIT=2`, `STRATA_SMALL_UNR=3`, `STRATA_ROUTE_TAIL_SKIP=7`
   (mit `STRATA_ROUTE_DUMP` vorher abschätzen), `--pcie-frac`-Sweep.

**Nicht** weiter verfolgen: alles aus §2, Expert-Tiering-Sweeps (Trefferquote ist bereits 93–99 %),
`--batch*`, `STRATA_L3_PF`, `--expert-cache-per-layer`, Rebuild `STRATA_WINDOW_MAX_T=16`.

---

## 5. Nachtrag: gezielte Antworten auf die Lead-Fragen (Checkpoint-Pool, Merge, Window-Warmup)

| Frage | Antwort | Beleg |
|---|---|---|
| **(c) Checkpoint-Pool `STRATA_CKPT_*`** | **Irrelevant für uns.** `STRATA_CKPT_POOL=1`, `_POOL_READY=4`, `STRATA_SLOT_CKPT_MOVE/SLOT_COPY_*`, `STRATA_BATCH_GDN_GROUPS/BATCH_ATTN_ROWS/BATCH_SELF_COMMIT/QSA_SLOTS` sind die **Parallel-Request-Stack-Tabelle** (`arch_defaults.cpp:226-238`) und werden nur über `apply_parallel_defaults_cuda(true, o.batch)` **bei `--batch >= 2`** gesetzt — und dieser Aufruf ist für gfx906 **nicht kompiliert** (`generate.cpp:4613`: `!#STRATA_USE_HIP && !#STRATA_HIP_GFX906`). `STRATA_CKPT_ASYNC` ist Conversation-Parking (`conversation_state.cpp:229`), nicht Decode. | `arch_defaults.cpp:226-238`, `generate.cpp:4613-4619,526-545` |
| **(d) `STRATA_ATTN_MERGE_V2`** | Folgt `STRATA_ATTN_DAILY` (bei uns aus) ⇒ **0/aus**; nur Wahl des Merge-Kernels (`attn_merge_v2_kernel` vs. `attn_merge_kernel`), erwarteter Effekt ~0. | `qsa_decode_attn.cu:1016-1030` |
| **(d) `STRATA_GR_NORM_FAST`** | Auf gfx906 **aus** (Default nur gfx12, `fused_gr.cu:1537-1551`). Aber: im **`STRATA_GR_SPLIT=1`-Pfad** wählt `gr_fast()`, ob `gr_norm_fast_kernel` läuft (`fused_gr.cu:4405-4415`). ⇒ Nur zusammen mit #1 sinnvoll: `STRATA_GR_SPLIT=1 STRATA_GR_NORM_FAST=1`. | `fused_gr.cu:1537-1551,4400-4424` |
| **(e) 1-Token-Kosten / Graph-Replay / `--verify-*` / Fenster-Warmup** | (i) **Es gibt keine `--verify-*`-CLI-Flags** — alle Verify-Schalter sind Envs (`STRATA_VERIFY_*`, §3.3). (ii) **`STRATA_WINDOW_WARM`** ist per Default **AN** und baut vor dem ersten Request je erlaubter Fensterbreite 1..S einen Dummy-Lauf (Graph/Capture) — das adressiert **nur die Latenz des ersten Requests**, nicht den steady-state-Durchsatz (`generate.cpp:16890-16910`). Kein Decode-Hebel. (iii) Graph-Replay ist bereits der Default („token graph hit path“, 1 Graph/Token, `--no-token-graph` ist der A/B-Rückschritt); der echte Hebel für die Zahl der **Kernel-Nodes pro Fenster** sind #3 (`STRATA_QFUSE`), #7 (`STRATA_FUSE_WAIT`) und #1 (`STRATA_GR_SPLIT`) — nicht `--verify-*`. | `grep -c '"--verify'` = 0; `generate.cpp:16890-16910,1143` |
| **(b) CPU-Pool/PCIe** | `STRATA_POOL_WORKERS` **existiert nicht**; Pool-Größe = `--pool-workers` (Default 0 → 5 hier, Log) / `STRATA_POOL_CORES` / `--aux-cpus` / `--host-core`. `STRATA_CPUEXP_*` betrifft den **q4lite-Standalone-Backend** (nicht `strata`/q4_lite-Geometrie) → hier tot. `STRATA_ADAPT_*`: `FETCH=0`, `OVERLAP=0`, `LAG=1`, `MID=ON`; `--pcie-frac` effektiv 0.55. Nutzen klein, weil Trefferquote 93–99 % (Log). | §3.2, `generate.cpp:871,2399-2406,2328-2352` |

**(a) Speculation/Fensterbreite — Kurzfassung:** `--mtp-hnorm pooled` (Default) / `--mtp-q4 ""` / `--suffix-draft 3` (**an**) /
`--lookup-chain 0` / `--lookup-max-t` effektiv **12** / `--mtp-max-t 0` (= `--spec`) / `--spec-min-p 0.0` (Config: 0.5) /
`STRATA_SPEC_FIXED` aus (nur bei `--deterministic` automatisch an). Die billigsten ungetesteten Hebel dieser Gruppe:
`--lookup-max-t 16`, `--lookup-chain 2`, `--mtp-q4 proj`, `--mtp-hnorm stream`, plus das **Draft-Vocab-Subset** (#2).
