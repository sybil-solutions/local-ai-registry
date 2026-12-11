# Grouped-MoE-Prefill-Hebel bei Inkling-2-Mini (gfx1100) — Auslotung 2026-12-08/09

Ziel: Den in der Task-Analyse als größten Prefill-Hebel identifizierten Block (MoE ~55 % der Prefill-Zeit)
angreifen — erst mit vorhandenen Kernel-Schaltern, dann mit einem Engine-Build aus Quellen und einem
gezielten Kernel-Variantenversuch. Qualitätsauflage: keine messbaren Änderungen (bit-exakt oder nachgewiesen
identische Ausgaben).

## 1. Profil (warum MoE?)

`STRATA_HIP_PROF=1`, 8K-Prompt, Default-Chunk 512, pro 512-Token-Schritt (~180–200 ms):

| Block | Zeit | Anteil |
|---|---:|---:|
| moe_w13 (gate+up, custom grouped) | 66–77 ms | **~39 %** |
| moe_w2_post (down, custom) | 28–32 ms | **~16 %** |
| res_ctrl / qkvrg / wo_post (dense) | 20 / 16 / 16 ms | ~28 % |
| attn (wächst mit Position) | 9→33 ms | 5–17 % |
| sconv_kv / moe_prep | 6 / 4,6 ms | ~6 % |

Rechnung: MoE-FLOPs pro 512-Token-Schritt ≈ 0,93 TFLOP (192 Experten-Visits/Token × 7,08 M Parameter × 2);
66–77 ms ⇒ **12–14 TFLOPS = 17–19 %** von 73,4 TFLOPS (gemessener FP16-Peak). Es ist weder Bandbreiten-
(14,5 GB/Schritt ≈ 16 ms bei 938 GB/s) noch WMMA-durchsatzgebunden: die Experten haben bei B=512 nur
m≈B·top8/128 = **32 Zeilen**, und der BM=128-Kernel lässt bei tm=32 nur 2 seiner 8 Waves rechnen.

## 2. Vorhandene Schalter (alle neutral)

| Variante | Prefill 8K | Bewertung |
|---|---:|---|
| Default | 2.676 tok/s | – |
| `STRATA_INK_TOPUP_MOE=1` (8-Wave-int8-Kernels, „bit-identisch") | 2.677 | neutral (unser Pack: SF4/MX8, nicht int8 → Pfad greift nicht) |
| `TOPUP_MAXB=512/1024` | 2.673 / 2.672 | neutral |
| `STRATA_INK_MAX_PREFILL_CHUNK=1024…8192` | 2.646–2.666 | neutral (**nicht** der echte Chunk-Schalter) |
| `STRATA_HIPBLASLT_MOE_MIN_B=64` (MoE über blasLt unpack-once) | 2.671 | neutral |
| Chunk 256/128 (kleiner) | 1.772 / 1.059 | deutlich schlechter |

## 3. Der echte Hebel: `--chunk` (Prefill-Batchgröße)

Der HIP-Prefill lief fest mit 512-Zeilen-Schritten (`cfg.bopts.chunk` Default), deshalb m≈32. Mit
`--chunk N` wächst der Batch und m pro Experte:

| `--chunk` | Prefill 16K-Prompt (--bench) | Δ |
|---|---:|---:|
| 512 (Default) | 2.556 tok/s | – |
| 1024 | 3.128 | +22 % |
| 2048 | 3.642 | +43 % |
| 4096 | 3.875 | +52 % |
| 8192 | bei 125K: **OOM** (scratch) | – |

Integriert (Server, 1 Slot, fp16-KV, DFlash 2, unsere `bench.py`-Panels; Decode unverändert):

| Config | Decode | Prefill 4K | Prefill 32K | 125K kalt | 128K kalt |
|---|---:|---:|---:|---:|---:|
| chunk 512 (Rezept) | 111,2 | 2.686 | 2.707 | 1.778 (TTFT 70,3 s) | – |
| chunk 1024 | ~111 | ~3.200 | ~3.300 | – | – |
| chunk 2048 | 111,0 | 3.712 | 3.524 | 2.094 | ~2.020 |
| chunk 4096 | 110,7 | **3.957** | **3.661** | **2.082–2.094** | **2.022 (TTFT 63,4 s)** |

MoE-Effizienz steigt wie erwartet: bei B=2048 w13 = 166 ms für 2048 Zeilen (81 µs/1k) statt 72 ms für 512
(140 µs/1k); w2 77 ms/2048 statt 31 ms/512. **Aber:** chunk 6144 lieferte bei 125K eine korrupte Antwort
(„Q<|content_text|>…") und chunk 8192 lief in einen Scratch-OOM — 4096 ist das sichere Maximum auf 24 GB.

## 4. Qualität: chunk > 512 ist ein Rundungs-Trade, kein Free Lunch

- Kurz-Panel (10 Prompts, T=0, content+reasoning): chunk 512, 1024, 2048, 4096 **10/10 identisch**.
- Needles: 66K / 111K / 125K / 128,2K — bei allen Chunk-Größen **exakt**.
- Lange Greedy-Generierung (gleicher Prompt, 94,8K / 106K / 115K / 123,8K / 129,5K):
  - 106K, 115K, 123,8K: chunk 1024/4096 **bit-identisch** zu 512.
  - **94,8K: Abweichung.** Frage „wie viele Zeilen erwähnen Pier 3" (wahr ≈194): chunk 512 = „200" (richtig),
    chunk 1024/4096 = „100" (falsch); ein chunk-4096-Lauf zeigte zusätzlich „survey survey survey"-Repetition.
  - chunk 512 und 1024 sind über Wiederholungen **deterministisch** (A/A identisch); chunk 4096 war beim
    ersten Lauf (vor weiteren langen Requests) nicht reproduzierbar (Lauf 1 ≠ Lauf 2/3, Ratio 0,939) — Hinweis
    auf eine batch-größenabhängige, nicht-deterministische Reduktion (vgl. `STRATA_INK_5090_PF_ATOMIC` für CUDA).
- **Fazit:** chunk > 512 verändert die Attention-Numerik so, dass einzelne Aufgaben (Zähl-/Aggregationsfragen)
  falsch beantwortet werden. Unter der Auflage „keine Qualitätseinbußen" **nicht adoptiert**; als Opt-in mit
  dokumentiertem Trade nutzbar (+22–52 % Prefill, +17 % bei 125–128K).

## 5. Eigener Kernel-Versuch (BM=32/8-Wave-Variante)

Idee: bei tm≈32 im BM=128-Kernel rechnen nur 2 von 8 Waves; eine BM=32-Variante mit 8 Waves über die
128-Spalten-Tile (jede Wave 2×16 Zeilen × 1×16 Spalten, gleiche K-Reihenfolge ⇒ bit-identisch erwartet)
sollte die WMMA-Auslastung vervierfachen.

Umsetzung: Engine aus Quellbaum (main 209be8e, Standalone-CMake, gfx1100, ROCm) gebaut — **Build ok**,
Version 0.1.74, Bench-Parität zum offiziellen 0.1.73: 2.633 vs 2.676 tok/s (−1,6 %, Build-Varianz). Neue
Kernel `k_moe_grouped_w13_situ_wmma_32_spec<CODEC_KIND>` + Dispatch für `64 ≤ B ≤ 512` gebaut (Patch:
`moe-kernel-smallm-attempt.diff`, 241 Zeilen). Ergebnis: **langsamer** — Prefill 2.512 statt 2.633,
`moe_w13` 74 statt 66–72 ms. Die Hypothese „Waves idlen, WMMA ist der Engpass" ist damit widerlegt; der
Kernel hängt an LDS-/Dequant-/Load-Arbeit, nicht an der WMMA-Auslastung. Patch zurückgerollt.

## 6. Empfehlung

1. **Rezept bleibt chunk 512** (bit-exakt verifiziert: Panel 10/10, Needles 3/3 bis 128,2K, deterministisch).
2. Wer den Prefill-Hebel will, kann `--chunk 2048/4096` als Opt-in nehmen: +30–47 % Prefill kurz, +17 % bei
   125K, Decode unverändert — mit dem dokumentierten Zähl-/Determinismus-Trade bei ~95K+.
3. **Engine-Patch mit echtem Free Lunch:** Attention weiter in 512er-Blöcken rechnen, aber MLP/MoE über
   2048–4096 Zeilen batchen (m≈128–256). Die MoE-Rechnung ist pro Zeile unabhängig und ihr K-Loop bleibt
   gleich ⇒ bit-identisch erwartbar; Aufwand mittel (Layer-Pipeline umbauen, KV-Zwischenspeicher),
   Potenzial: die gemessenen +20–35 % Prefill ohne Qualitäts-Trade.

## Dateien
`moe-kernel-smallm-attempt.diff` (Kernel-Patch), `quality/bound-*.json` (Lang-Kontext-A/B), `quality/*.json`,
`QUALITY-PROBE.md`, Bench-/Profil-Logs in `/tmp/serve-*.log`, `PLAN.md` (Phase 7).
