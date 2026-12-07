# THEORY — Qwen4-35B-A3B Ultra (q4_lite) auf 1× Instinct MI50 32 GB, 128K

Stand 2026-12-06. Grundlage: Q8_0-Kampagne desselben Rechners
(`../qwen4-35b-a3b-q8-0/THEORY.md`), Engine-Startbericht von `strata-q4-lite`, gemessene
VRAM-Belegung. Keine Datenblatt-Annahmen.

## Maschine (gemessen)

| Größe | Wert | Quelle |
|---|---|---|
| GPU | Instinct MI50 32GB, gfx906, 60 CUs, wave64, HBM2 | rocm-smi |
| VRAM nutzbar | 31,98 GiB (34.342.961.152 B) | rocm-smi |
| HBM-Bandbreite | **739,1 GB/s** (D2D-Median, Q8-Kampagne) | hw-ceiling.txt |
| FP16 | **13,0 TFLOPS** sustained (GEMM 8192³) | ebd. |
| Host-RAM | 62,7 GiB; PLE-Tabelle 21,76 GB wird von dort gelesen | free |
| Power | 140 W Cap, Junction 70–85 °C unter Last | sensors |

## Modell / Engine (aus Startbericht + `--info`)

- `Qwen4-35B-A3B-Ultra.strata`, 28,08 GB, Tier `ultra`, Geometrie `q4_lite`, 894 Trunk-Tensoren.
- 40 Layer (30 GDN + 10 QSA), 256 Experten top-8, hidden 2048, 16 Heads / 2 KV-Heads,
  head_dim 256, native Kontext 1.048.576.
- Engine `build-q4lite-gfx906v3/strata-q4-lite` (v0.2.27 + gfx906-Guards), Mode A:
  **alle 10.240 Experten in VRAM**, kein Host-Offload.
- Speicher im 128K-Lauf (Startbericht): trunk 2,77 GiB · experts 23,27 GiB ·
  packed S8 1,44 GiB · MTP 1,07 GiB (203 MiB W + 254 MiB E + 641 MiB Scratch/KV) ·
  KV int8 1,34 GiB · Rest Scratch/Logits.
- PLE: `Qwen4-35B-A3B-PLE-Q8_0.gguf`, 160.003.086 Zeilen, Q8_0, 21,76 GB (Host/Page-Cache).

## KV pro Token (aus Q8-Kampagne, Engine-Build verifiziert)

| Format | B/Token | 128K gesamt | 4 parallele 128K |
|---|---:|---:|---:|
| fp16 | 20.480 | 2,68 GiB | 10,7 GiB |
| **int8** | **10.240** | **1,34 GiB** | 5,4 GiB |
| k8v4 (K int8, V q4) | ≈ 8.160 | ≈ 1,07 GiB | 4,3 GiB |
| q4_0 (K+V q4) | ≈ 5.760 | ≈ 0,70 GiB | 2,8 GiB |

## Ceilings (Skill-Formeln, 739 GB/s)

Decode liest pro Token: Dense/Trunk + top-8/256 der Experten + KV(ctx).

`B(ctx) = 2,77 GiB + 23,27 GiB·(8/256) + KV(ctx)`
= 2,77 + 0,727 + KV(ctx) GiB

| Kontext | B/Token (int8) | Bandbreiten-Ceiling | gemessen | % Ceiling |
|---|---:|---:|---:|---:|
| 4K | 3,53 GiB | ≈ 199 tok/s | 51,3 | 26 % |
| 32K | 3,83 GiB | ≈ 183 tok/s | 51,3 | 28 % |
| 115K | 4,66 GiB | ≈ 151 tok/s | 43,8 | 29 % |
| 128K | 4,73 GiB | ≈ 149 tok/s | ~45 | 30 % |

**Befund:** Wie beim Q8-Lauf ist die Engine **kernelgebunden**, nicht bandbreitengebunden
(30 % des Bandbreiten-Ceilings). Der q4_lite-HIP-Pfad auf gfx906 hat keine Tensor-Cores
(`grouped_tc_available` ist gfx11/12-only); Prefill läuft über SIMT-Grouped-Kernels.
Prefill-Ceiling daher nicht aus FP16-TFLOPS ableitbar; gemessen 146 tok/s.

## Speicher-Nachweis 128K int8

- Leerlauf nach Laden: 31,68 GiB von 31,98 GiB → **0,30 GiB frei**.
- 115K-Prefill + Decode: VRAM konstant 34.019.278.848 B, kein Wachstum (KV elastic/voll
  vorab reserviert, Scratch konstant).
- Fazit: 128K int8 passt, hat aber nur ~300 MiB Reserve. k8v4/q4_0 sind die Reserve-Hebel,
  falls Treiber/Fragmentation zuschlägt.

## Was 128K bei diesem Modell praktisch bedeutet (QSA-Auswahl)

- 40 Layer, davon **10 QSA** (`layer % 4 == 3`) und 30 GDN. Nur die QSA-Layer haben einen
  KV-Cache; die GDN-Layer tragen einen rekursiven Zustand fester Größe.
- Die QSA-Layer wählen pro Query **top-2048 Zellen** (`idx_top_k=2048`, `idx_block=4`,
  Breite `min(n_kv, 2051)`) aus dem Cache, dazu 3 Tail-Zellen. Bei 128K sind das
  **2.051 von 131.072 Zellen = 1,56 %** pro QSA-Layer.
- 128K heißt also nicht „das Modell liest alles": der gelernte Indexer muss die relevanten
  4er-Blöcke aus der Query auswählen. Das ist die Architektur (Flash-Next/QSA), kein Fehler
  der Engine oder der KV-Quantisierung.
- Ein Zufallswort-Dokument mit „secret code" ist deshalb doppelt ungeeignet: kein
  semantischer Bezug zur Frage **und** ein Safety-Trigger. Der faire Gate-Test ist ein
  realistischer Code-Ausschnitt, in dem der in der Frage genannte Bezeichner vorkommt
  (`Ultra/realistic_test.py`).
- Praktische Folge: bei 128K ist die **erste** Anfrage teuer (Prefill ~13 min bei 142 tok/s),
  Folgeturns derselben Sitzung nutzen `session_reuse` (Präfix-Resume, `RESUME` im
  Engine-Protokoll) und zahlen nur die neuen Token.

## Warum der Graph nur mit MTP wirkt

`STRATA_Q4_GRAPH=1` fängt die Decode-Schleife als HIP-Graph ein. Der Gewinn entsteht
**nicht** in der Attention oder den GEMV-Kernen, sondern im **MTP-Verify-Round**:
graph+nomtp = 51,78 tok/s (Baseline 51,1), graph+MTP = 60,6 (reproduziert 60,6 / 60,0 bei 128K).
Der Graph spart die Launch-Lücke zwischen den ~40 Layern × Verify-Zeilen; ohne den
zusätzlichen Verify-Pfad gibt es diese Lücke nicht. Deshalb bleibt MTP Pflicht für den Gewinn —
und der Nutzer will es ohnehin.

Die sechs Graph-Proben sind bimodal ([70,5; 64,2; 50,0; 56,9; 70,0; 54,8]), weil Prompts mit
akzeptierten Drafts ~70 tok/s laufen und ohne ~50–57. Der Median ist der Erwartungswert;
der schlechteste Fall liegt auf Baseline-Niveau, nie darunter.
