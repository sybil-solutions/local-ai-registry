# THEORY — Qwen4-35B-A3B UD-Q4_K_XL @ 128K, RX 7900 XTX

Stand 2026-12-07. Alle Zahlen dieses Laufs, sofern nicht anders markiert.

## Hardware (gemessen)
- GPU: RX 7900 XTX, 25,75 GB VRAM nominal, gfx1100, 320 W / −20 mV / MCLK 1300 (LACT aktuell)
- VRAM-Bandbreite gemessen (`gpu-tuning/bw`, HIP copy): **721,8 GB/s** (Spec 960 GB/s → 75 %)
- PCIe host→device: 28,5 GB/s (Engine-Log)
- CPU: Ryzen 9 7900X, 12 Kerne / 24 Threads; Engine-Pool: 11 Worker auf physischen Kernen + Host
- RAM: 30 GB, davon 19,92 GiB Expert-Arena + PLE 11,5 GB direkt von SSD

## Modell / Lauf
- Pack: `pack-q4kxl` (dense.bin 782 MB) + native GGUF 24,1 GB (Trunk-View), PLE-Shard IQ3_XXS 11,5 GB (SSD, direkt)
- Experten: 40 Layer × 256 = **10.240 Slots**, 19,92 GiB total ⇒ **2,04 MB/Slot**
- Expert-Cache bei 128K: **7.637 Slots** (14,86 GiB) statisch aus `expert-profile.bin`
- **Trefferrate im Decode gemessen: 96–98 %** (nicht die 69 % aus dem Start-Log)
- MTP-Draft-Layer: 2.071 MiB (dense 580 + Experten 816 + eigener Kopf `output.weight` 540 MB Q8 + `token_embd` 540 MB Q8)
- KV: int8 = 11,6 KiB/Token ⇒ 128K ≈ **1,45 GiB**
- Head (Zielmodell): Q6_K 397,9 MiB; Q8_PACKED 1.275 MiB; HC_Q8 0,34 GiB

## Decode — Bytes pro Schritt (spec 4, ~4 Token/Schritt akzeptiert)
| Posten | GB/Schritt |
|---|---:|
| Verify: dense (Q8 packed 1,28 + HC 0,34 + Head 0,40) | ~2,0 |
| Verify: Experten, Union über 5 Zeilen (~30–35 je Layer) | ~2,4–2,8 |
| Draft 4×: dense 0,58 + Experten 0,03 + **eigener Kopf 0,54** | ~4,6 |
| **Summe** | **~9,0–9,4** |
| pro emittiertem Token (÷4) | ~2,3 |
| Ceiling bei 721,8 GB/s | **~310 tok/s** |
| gemessen Baseline | 136,8 tok/s ⇒ **44 %** |

Der Draft-Kopf (540 MB Q8, volle 248.320 Zeilen) wird pro Draft-Token gelesen — 4× pro Schritt,
~2,2 GB/Schritt ≈ 24 % aller Bytes. Das ist der größte Einzelposten und der Hebel mit der
besten Aussicht (Skill-Lever „Draft-LM-Head prunen“: –27 % Bytes auf B70).

Kleine-GEMV-Effizienz auf RDNA3 (10–25 % der Peak-Bandbreite) senkt den realistischen Boden auf
~150–200 tok/s; das ist die Größenordnung, in der die 131–137 tok/s liegen.

## Prefill (compute bound)
- 2 × ~3 Mrd. aktive Parameter/Token ≈ 6 GFLOP/Token + Attention
- gemessen (unser Build, 128K): 3.615–3.635 tok/s @21,5K Token; offizielle Engine 0.1.75.1: 4.145 tok/s (+14 %)
- praktisches Ceiling ~4,5–5.000 tok/s (≈25–29 TFLOPS von ~122 TFLOPS Peak)

## KV
- int8: 1,45 GiB @128K. q4_0: 0,88 GiB (−0,57 GiB ⇒ +~280 Slots, Qualitäts-Trade).
- 128K-Fenster bleibt das harte Kriterium: Long-Context-Needle bei ~100K muss exakt treffen.

## Messgrenzen
- c1 = Median aus 4–6 × 512-Token-Panel, T=0; Rauschen ±5–8 % (gemessen: identische Config 129,5 vs 136,8 = 5,4 %)
- prefill_4096 ist bei 2.809 Token kurz und TTFT-dominiert ⇒ verrauscht; 32K-Zelle ist die belastbare.
- Kein cN im Screening (parallel=1); Aggregat separat gemessen.
