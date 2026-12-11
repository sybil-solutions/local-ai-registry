# THEORY — Ceilings für Inkling-2-Mini SQ-20 auf RX 7900 XTX (gfx1100)

## Hardware (gemessen, 2026-12-08)
- Read-Bandbreite (eigener Vector-Load-Kernel, 2 GiB, 10 Iterationen): **938,6 GB/s** (Spec ~960 GB/s).
  D2D-copy über SDMA: 393,8 GB/s (nicht repräsentativ für HBM-Reads).
- FP16-GEMM (rocblas-bench, 4096³): **73,4 TFLOPS** (Spec-Peak ~122,8 TFLOPS → 60 % gemessen).
- Power-Cap 320 W (LACT-Profil `LLM`: −160 mV, MCLK 1300); Decode: GPU-Use 98–100 %, 307–314 W → GPU-gebunden.
- Clocks unter Decode: Sclk ≈ 3,1–3,3 GHz.

## Modell (Inkling-2-Mini SQ-20, .strata v1.1)
- 24 physische Layer → 48 Visits, hidden 2304, 128 Experten/Layer, top-8, vocab 200.058, DFlash2-Drafter.
- SQ-20: dense 3,67 GB + Expert-Bodies 15,68 GB / 3.072 Experten = **5,1 MB/Experte**, LM-Head ~0,35 GB.
- KV: 32 KiB/Token FP16 (8 globale Visits) + 0,17 GB SWA/ShortConv; FP8 = 16 KiB/Token.

## Decode-Ceiling (memory-bound, Skill-Formel)
Ohne Draft, kurzer Kontext:
```
B = dense 3,67 GB + 48 visits × 8 Experten × 5,1 MB + LM-Head 0,35 GB ≈ 5,97 GB/Token
ceiling = 938,6 GB/s / 5,97 GB = 157 tok/s
```
Gemessen exakt: **111,3 tok/s = 71 % des Ceilings**. Mit L2 (96 MB) für heiße Experten liegt das reale
Ceiling höher (Schätzung 180–220); der Abstand ist dann größer → Luft für bessere Expert-Gather/Kernels.
Mit DFlash2 (Akzeptanz ≈1,26 Token/Step, gemessen 88,3 → 111,3): Ceiling ≈ 157 × 1,26 ≈ **198 tok/s**, gemessen 56 %.

Long context (K ≈ 109.368 Token): KV-Read = 109.368 × 32 KiB = **3,50 GB/Token** obendrauf:
B ≈ 9,47 GB → ceiling ≈ 99 tok/s; gemessen **67,7 tok/s = 68 %**.

## Prefill-Ceiling (compute-bound, Skill-Formel)
```
flops/token ≈ 2 × 5,4B looped-active = 10,8 GFLOP (+ Attention)
practical ceiling = 0,5 × 73,4 TFLOPS / 10,8 GFLOP ≈ 3.400 tok/s
```
Gemessen 32K: **2.709 tok/s = 79 %** des praktischen Ceilings; 4K: 2.687. Bei 109K fällt es auf 1.888 tok/s
(Attention O(n²) + KV), das ist erwartbar. → Prefill ist nahe am praktischen Ceiling; Config-Hebel dort klein
(chunk/vision neutral bestätigt).

## KV-Budget (128K, 1 Slot)
FP16: 131.072 × 32 KiB = 4,0 GB + 0,17 GB SWA ≈ 4,2 GB; passt neben 18,0 GB Gewichten + 0,55 GB Drafter +
0,64 GB Vision + 1,3 GB Treiber in 24 GiB (Auto-Fit wählt FP8 erst bei >1 Slot, s. Phase 0).
Live-Speicher: 14,66 GiB Expert-Pool + elastische KV-Chunks (2 MiB) + 0,55 GB Drafter.

## Erwartete nächste Hebel (nach Ceiling-Lücke)
1. MCLK 1300 → 1350/1400: Decode ist bandbreitengebunden (~71 %), +3,8 %/+7,7 % BW → +2–5 % Decode. (LACT)
2. KV FP8 bei langem Kontext: halbiert 3,5 GB KV-Read auf 1,75 GB → Ceiling 99 → 122 tok/s, falls die
   FP8-Attention nicht mehr kostet als sie spart. Test bei 109K.
3. Turbo (Tail-Skip): −3 % Expert-Reads, gemessen +7,3 % Decode (2 Paare), KL ~1e−3 → labelled lossy.
4. Weniger Bytes/Token: SQ-15 (13,36 GiB, −21 % Expert-Bytes) / SQ-10 (9,75 GiB) als Quant-Lever (Qualitäts-Trade).
5. Drafter-Tuning (Beam 4, Draft-Adapt), Kernel-/ISA-Arbeit erst nach Plateau der Config-Hebel.
