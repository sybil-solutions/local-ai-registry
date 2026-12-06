# THEORY — Qwen4-35B-A3B auf 1× Instinct MI50 32 GB (gfx906), 140 W

**Ceilings zuerst** (sybil-Skill §1, `references/ceilings.md`): Hardware messen, nicht Datenblatt.

## Maschine (gemessen, nicht Datenblatt)

| Größe | Wert | Quelle |
|---|---|---|
| GPU | Instinct MI50 32GB, gfx906, 60 CUs (240 SIMD), wave64, HBM2 32 GiB | `strata-device`, `rocm-smi` |
| VRAM nutzbar | 31,98 GiB | Engine-Start-Log |
| HBM-Bandbreite | **739,1 GB/s** (D2D-Median, Vorgänger-Kampagne) | `strata-optimisation/hw-ceiling.txt` |
| FP16 | **13,0 TFLOPS** sustained (GEMM 8192³) | ebd. |
| PCIe | 28,6 GB/s host→device (Gen4 x16) | Engine-Log „PCIe probe" |
| Power | 140 W Cap (LACT), Junction 70–85 °C unter Last | `sensors`, thermal.log |
| CPU | Ryzen 5 5600X, 6C/12T, AVX2+FMA+F16C (kein AVX-512/VNNI) | `/proc/cpuinfo` |

## Modell (aus HF-config + Engine-Log, keine Annahmen)

- Architektur `qwen4_moe` / `qwen4exp` (Strata): 40 Layer, **256 Experten top-8**, hidden 2048,
  16 Heads / 2 KV-Heads, head_dim 256, **10 Full-Attention-Layer + 30 GDN (linear attention)**,
  3B aktiv / 35B total, 1.048.576 Kontext, MTP-Layer (1 Layer), PLE/Engram-Tabelle (250M Zeilen).
- KV (aus Engine-Build): nur die 10 Full-Attn-Layer cachen: **20.480 B/token fp16, 10.240 B int8**;
  32K int8 = 0,32 GiB, **128K int8 = 1,34 GiB**.
- Trunk-View 40 Layer: Q4_K_XL 24,13 GB, Q8_0 38,2 GB. Native-Pack (Dense getrennt): 0,78–0,81 GB.
- Experten: Q4_K_XL ≈ 17–21 GB (4,5 bit), Q8_0 **34,23 GB** (3,19 MiB/Experte × 10.240).

## Ceilings (Formeln des Skills)

Decode bandbreitengebunden: `B = dense + experts·(top_k/n_experts) + lm_head + kv·ctx`
Encode compute-gebunden: `F(L) ≈ 2·active_params + 4·n_full_attn·heads·head_dim·(L/2)`; 50 % der Peak-FLOPs.

| Metrik | Q8_0 | Q4_K_XL | Basis |
|---|---:|---:|---|
| Decode-Bytes @4K / @32K / @128K | 4,12 / 4,40 / 5,42 GB | 2,22 / 2,50 / 3,52 GB | Experten + Dense + Head + KV (int8) |
| **c1 @4K / @32K / @128K** | **≈180 / 168 / 136 tok/s** | **≈333 / 296 / 210 tok/s** | 739 GB/s |
| Encode @4K/32K | ≈655–730 / 530–577 tok/s | identisch | 50 % × 13 TFLOPS |

## Messstand (05.12., natural-stop, Server-Usage, Denken aus)

| Profil | c1 Decode | % Q8-Ceiling @4K | Prefill 4K/16K | % Encode-Ceiling |
|---|---:|---:|---:|---:|
| Q4_K_XL, spec2, alle 10.240 Experten in VRAM | **63,77** | – (Ceiling 333 → 19 %) | 582 / 734 | 89 / 127 % |
| Q8_0, spec2, 8.906/10.240 in VRAM | **52,05** | 29 % | 711 / 750 | 108 / 130 % |
| Q8_0 + MTP spec2, 8.286 Slots (offizieller Harness) | **77,04** | 43–49 % | 696 / 756 (32K 752) | 106 / 131 % |

**Befund:** Encode ist am bzw. über dem praktischen Ceiling (compute-bound, quant-unabhängig) — kein
Kopfraum. Decode ist Kopfraum; der dominante Hebel ist die **Per-Window-Kosten** (bei T=1 ~15–18 ms/Token
overhead), nicht die Bandbreite: Speculation/MTP senkt die Kosten pro Token, weil ein Verify-Fenster
mehrere Token prüft. MTP spec2 (Acceptance 87-89 %) brachte +35 % (Q8) bzw. +17 % (Q4).

**IQ-Check (Mode-7-Hypothese):** UD-IQ4_XS (gleiche Qualitätsklasse wie Q4_K_XL, IQ-Format, alle 10.240
Experten in 16,25 GiB VRAM) misst 68,49 tok/s gegen 66,71 tok/s für Q4_K_XL — **+2,7 %**, kein Durchbruch.
Der gfx906-Mode-7-Expertenpfad (IQ-only) zahlt sich für die qwen4-Geometrie auf diesem Engine-Build nicht
aus; die CUDA-Layout-Kernel sind hier bereits der Pfad.

## Runde 2: Profil und praktisches Ceiling (05.12.)

Mit `STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1` gemessen (Fenster T≈1,5–1,8 Token):

```
24,0 ms/Fenster = adapt wait 0,35 + verify 21,84 (GPU-reach wait 18,85 + per-layer host 1,75) + draft 1,78
GPU-Stages 22,6 ms: GDN 30 Layer ~17,0 | QSA 10 Layer ~5,4
  davon shared+quant 2,24 · VRAM-Experten-GEMV 2,59 · HC down/up 2,6 · out-proj 1,3 · q8+qkv gemv 1,4
       · head 1,1 · QSA q+q-idx 1,05 · attention 0,6 · router 0,65 · Rest (conv/ab/z/rec/waits) ~2,5
```

**Die Engine ist auf dieser Karte GPU-kernelgebunden** (18–19 von 24 ms), nicht bandbreitengebunden.
Die Bandbreiten-Ceilings (157–180 tok/s) unterstellen perfekte GEMV-Kernel; die generischen
q4_lite-Kernel erreichen auf gfx906 (wave64, keine Matrix-Cores, 60 CU) einen Bruchteil davon.
Praktisches Ceiling dieser Engine auf dieser Karte: **~80–85 tok/s** (79–82 gemessen = ~95 %).
Der q4-spezifische Standalone-`strata-q4-lite`-Engine wäre der einzige strukturelle Ausweg, sein
HIP-Pfad ist aber RDNA-only (WMMA/`mma.h`, CUDA-Launch-Attribute) → Kernel-Port, kein Build-Flag.

**Finale Messung Runde 2 (128K, tuned Build + Draft-Vocab en + row-cache 8M + QFUSE):**
offizieller Bench c1 **79,29** (86,4/80,9/71,4/77,1/83,9/77,6; frühere Reproduktion 79,07), Probe
**82,56** (10 Reps), Prefill 669,5/756,6 (4K/32K), Determinismus byte-identisch, Soak 12× und 2× 45 Zyklen
ohne Fehler (Junction 83–85 °C).

**Einordnung gegen das Bandbreiten-Ceiling:** 79–83 tok/s sind bei kurzem Kontext (4,12 GB/Token → 180)
**44–46 %**, mit vollem 128K-KV (5,42 GB/Token → 136) **58–61 %**. Die im Decode erreichte Bandbreite ist
430–470 GB/s = 58–64 % von 739 — die Kernel, nicht der Speicher, sind der Engpass.


## Nachtrag 06.12.: Ultra-Pack-Pfad (Standalone-Engine, gfx906)

Der separate `strata-q4-lite`-Engine (0.1.74.2) wurde über eine rocBLAS-Route für gfx906 gebaut
(`build-q4lite-gfx906v3/strata-q4-lite-rocblas`) und lädt das Vendor-Pack `Qwen4-35B-A3B-Ultra.strata`
(28,08 GB, q4_lite) mit allen 10.240 Experten in 23,27 GiB VRAM + MTP + KV int8 (31,60/31,98 GiB belegt):

| Metrik | Ultra (Standalone) | Q8_0 (Generic) |
|---|---:|---:|
| Decode kurz | 51,3 → **60,1** (Graph + MTP) | **79–83** |
| Prefill 4K/16K/32K | 146,9 / 146,3 / 146,0 | **670 / 772 / 753** |
| Decode 112K | 50,7 | – |

Der Ultra-Pfad ist der Qualitäts-Tier (97,62 % Token-Match), aber **nicht der Speed-Pfad**: der
gfx906-Prefill der Standalone-Engine (rocBLAS) ist ~4,6× langsamer als die generischen Kernel. Für die
Ceiling-Frage ändert das nichts — die Generic-Engine bleibt bei ~80–85 tok/s Decode das schnellste
verifizierte Setup auf dieser Karte.
