# PLAN — Qwen4-35B-A3B auf MI50 (gfx906), Nacht 2026-12-04/05

> Dieses Dokument beschreibt Runde 1 (Nacht). Der finale Stand nach Runde 2 (tuned Build, Draft-Vocab,
> 45-Zyklen-Soaks, Lab-Re-Run) steht in `REPORT.md` §„Runde 2“ und `round2/PLAN.md`; einzelne Zahlen hier
> sind bewusst Runde-1-Stand.

**Ziel (Nutzer):** q4-lite-Engine + Q4_K_XL + ~Q8 lokal lauffähig; danach Decode/Encode für das Q8-Modell
nach dem sybil-Skill (`sybil-solutions/inference-optimisation-skill`, main + `fix/natural-stop-benchmarks` +
`docs/publish-to-local-ai-registry`) optimieren; Q4-K_XL als Proxy; Ergebnisse PR-fähig (Local AI registry);
MI50 ≤ 140 W, nicht dauerhaft ≥ 90 °C; Zeit bis 09:00.

**Umgebung:** <host> · Ryzen 5 5600X (12 Threads) · 62,7 GiB RAM · MI50 32 GB (gfx906, KFD 1, 140 W Cap) ·
RX 5700 XT (gfx1010, KFD 0, Display) · System-ROCm 10.2 (ohne HIP/rocBLAS) → Community-ROCm 7.14
(`mixa3607/rocm-gfx906:7.14-complete`) für Build + Laufzeit · Strata 0.2.27 / Control 0.1.74.4 ·
Engine selbst gebaut: 0.2.27 `f73230d` + 4 gfx906-Guards (#7787 ×2, `peer_experts`, `cudaErrorInvalidValue`
+ `__forceinline__`-Fallback, später optional `-DSTRATA_NO_KV_FP8=ON`), gcc→n/a,
`-DSTRATA_HIP_GFX906=ON -DSTRATA_GEOMETRY=q4_lite`, Target `strata` (0.1.74.2, 27 MiB).

**Modelle:**
| Rolle | Datei | Größe | Status |
|---|---|---|---|
| Q4_K_XL Shard 1 | `UD-Q4_K_XL/...00001-of-00002.gguf` | 24 719 106 144 B | ✓ |
| Q4_K_XL Shard 2 (PLE) | `UD-Q4_K_XL/shard2.gguf` | 11 520 258 240 B | lädt |
| Q4_K_XL Trunk-View | `UD-Q4_K_XL/trunk40.gguf` | 24 125 226 112 B | ✓ |
| Q4_K_XL Pack (`--compat-bf16`) | `packs/pack-UD-Q4_K_XL/` (dense 810 MB) | | ✓ |
| Expert-Profil 40×256 | `expert-profile-40x256.bin` | 81 944 B | ✓ |
| Q8_0 Shard 1 | `Q8_0/...00001-of-00002.gguf` | 38,2 GB | lädt |
| Q8_0 Shard 2 (PLE) | `Q8_0/shard2.gguf` | 21,76 GB | wartet |
| MTP-Sidecar (optional) | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2 006 805 984 B | lädt |

**Run-Configs:** `~/.local/share/strata/install/strata-qwen4-35b-a3b-ud-q4_k_xl.json` (Port 8080) und
`strata-qwen4-35b-a3b-ud-q8_0.json` (Port 8081); `exe` = eigener gfx906-Build, `gpu: [1]` (MI50 = HIP 1,
5700 XT = HIP 0 wird ausgeblendet), `backend: hip`, `env` mit `LD_LIBRARY_PATH` auf die extrahierte ROCm-7.14.

## Ceilings (Methodik: ceiling zuerst; Werte aus `qwen4-night/methodology.md`, Host-Messung)

- HBM-Bandbreite praktisch **739,1 GB/s** (MI50, gemessen), fp16 ~13,0 TFLOPS effektiv.
- Qwen4-35B-A3B: 40 Layer, 256 Experten top-8, 3B aktiv, hybrid GDN/QSA (nur 10 Full-Attention-Layer).
- **Q8_0** Experten 34,23 GB (3,19 MiB/Experte), Dense ~4,0 GB → VRAM fasst nicht alles → Experten-Tiering.
- Erwartungs-Ceilings: Q8_0 Decode **≈157–180 tok/s**, Q4_K_XL Decode **≈263–333 tok/s**, Encode
  quant-unabhängig **≈530–730 tok/s** (theoretisch/praktisch nach Skill-Regel).

## Gates / Protokoll (sybil-Skill + Kampagnen-Erfahrung)

1. Eine Änderung pro Experiment, Kontrolle davor/danach, ≥6 Decode-Samples, Median.
2. Kein `max_tokens`/`max_completion_tokens`; natürlicher Stop (`finish_reason=stop`) + Server-`usage` Pflicht.
3. Phasen-Drift: ±4 % in Phase, ±15 % zwischen Phasen; A/A-Kalibrierung ±1,5 %; nur verschränkte A/B werten.
4. GPU-Jobs serialisieren (`QUEUE_LOCK`), eine Karte, keine Fremdlast.
5. Nachweis: Greedy-Äquivalenz bei „lossless"-Änderungen, Needle bei ~50 %/100 % Kontext, Soak.
6. Registry-Gates (Lab): load, chat, reasoning, tools, context (85 % Fenster), speed **≥15 tok/s**.

## Nachtplan

| Zeit | Schritt |
|---|---|
| 02:25 | Downloads Q4_K_XL + Q8_0 + MTP (26 MB/s aggregiert) |
| 02:32 | Engine-Build gfx906/q4_lite ✓ (0.1.74.2) |
| 02:35 | Q4_K_XL: Split → Trunk 24,1 GB ✓ |
| 02:37 | Q4_K_XL: Pack + Profil ✓ |
| ~02:52 | Q4_K_XL-Server up → erster Token (Ziel 1) |
| ~03:20 | Q8_0: Split + Pack → Server up (Ziel 2) |
| 03:30–08:00 | Q8-Optimierung (Decode/Prefill), Q4_K_XL als Proxy, Ledger |
| 08:00–09:00 | PR-Paket: Registry-Card/Launch/Recipe + Bench-Report + Ledger + Guards-Patch |

## Gemessene Baseline (05.12., natural-stop, Server-Usage)

| Profil (Config) | c1 Decode tok/s (Median 6) | c1 alle | c2 agg | Prefill 4K | Prefill 16K | TTFT kurz | ok |
|---|---:|---|---:|---:|---:|---:|---|
| **Q4_K_XL**, 32K, int8, spec2, alle 10240 Experten in VRAM (19,92 GiB) | **63,77** | 74,0/63,5/64,1/63,4/67,7/62,0 | 68,65 | 581,5 | 733,6 | 234 ms | ja |
| **Q8_0**, 32K, int8, spec2, 8906/10240 Experten in VRAM (27,72 GiB), 1334 in RAM | **52,05** | 57,3/51,5/48,6/49,6/52,6/52,8 | 62,14 | 710,8 | 750,4 | 262 ms | ja |

- Q4_K_XL: Decode 19 % des praktischen Ceilings (333), Prefill 100 %+ (Encode am Ceiling).
- Q8_0: Decode 30–33 % des Ceilings (157–180), Prefill 103–142 % (über der Schätzung, compute-bound).
- Probe (kurze natürliche Stops, 6 Reps, Warm-up verworfen): Q4 66,4–66,7 tok/s; Q8 58,5 tok/s.
- **MTP-Drafter** (mtp_qwen4_rt.py aus Unsloth-Sidecar, 1,9 GB): Q8 + MTP spec4 = 65,2 (Probe), spec3 = **67,6** (Probe), Acceptance 60–80 % (Logs: 5/6, 7/10, 8/10), Experten-Cache dann 8286–8519 Slots.
- Thermal 140 W unter Last: Junction 70–82 °C, Edge 55–61 °C, mem 60–66 °C → Ziel (<90 °C) eingehalten.

## Optimierungsrunde (03:10–03:35, Probe = 1 Warm-up + 6 kurze natürliche Stops, Median)

Basis: Q8_0, 32K, int8 KV. **A/A-Kalibrierung:** MTP3-Kontrolle 74,41 → 72,93 (±2 % Phasendrift),
MTP2-Kontrolle 81,86 → 82,38 (±0,6 %). Alle Vergleiche innerhalb einer Phase.

| Arm | Median tok/s | Δ zur Kontrolle | Urteil |
|---|---:|---:|---|
| Q8_0 Baseline, spec2, kein MTP | 60,75 | – | Kontrolle |
| **+ MTP spec2 (K=2, Acceptance 88 %)** | **81,86 / 82,38** | **+35 %** | **Sieger** |
| + MTP spec3 | 74,41 / 72,93 | +22 % | verworfen |
| + MTP spec4 | 69,06 | +14 % | verworfen |
| + MTP spec5 | 68,53 | +13 % | verworfen |
| MTP2 + spec-min-p 0,3 / 0,7 / 0,9 | 79,51 / 69,05 / 62,75 | ≤ 0 | verworfen (Default 0,5 bleibt) |
| MTP2 + STRATA_LFUSE=1 | 77,32 | −6 % | verworfen |
| MTP3 + SH_STREAM=1 | 74,29 | ±0 | Rauschen |
| MTP3 + HC_Q8=1 | 72,27 | −3 % | verworfen |
| MTP3 + HEAD_MIX_MULTI=1 | 72,69 | −2 % | verworfen |
| MTP3 + VERIFY_QDEDUP/MULTI_BLOCK_ARGMAX | 72,94 | −2 % | verworfen |
| MTP3 + Q4_OPT=0 | 68,91 | −7 % | verworfen (q4_opt an ist besser) |
| MTP3 + DEQUANT_WIDE/MMVF_ROWS | 72,14 | −3 % | verworfen |
| MTP3 + GDN_CHUNKED=1 | 73,06 | ±0 | Rauschen |
| MTP3 + prefill 4096 | 72,33 | ±0 (Decode) | offen für Encode |
| Q4_K_XL + MTP spec3 (Proxy) | 77,52 | (Q4-Basis 66,4 → +17 %) | Proxy-Ergebnis |

**Finale Config Runde 1 (Registry-Recipe):** Q8_0, MTP, `--spec 2` (min-p Default 0,5), 128K int8-KV,
Expert-Cache 7.895 Slots (24,58 GiB VRAM), keine Env-Schalter. (Runde 2 ergänzt Tuned-Build, Draft-Vocab
`en`, `--ple-row-cache 8388608` und `STRATA_QFUSE=1`; siehe `round2/PLAN.md`.)

### Finale Messung (offizieller Harness, 32K, natural stop, 6 Reps)

| Metrik | Q8_0 Baseline | **Q8_0 + MTP2** | Δ |
|---|---:|---:|---:|
| c1 Decode (Median) | 52,05 | **77,04** (86,0/79,5/72,1/74,6/83,7/71,4) | **+48 %** |
| c2 Aggregat | 62,14 | **82,85** | +33 % |
| Prefill 4K / 16K / 32K | 710,8 / 750,4 / – | **696,3 / 756,0 / 751,6** | ±0 |
| TTFT kurz | 262 ms | 296 ms | ±0 |
| 128K-Config Probe | – | **79,42** (7.895 Slots) | – |

### Gates (nach der Optimierung, 128K-MTP2-Config)

| Gate | Ergebnis |
|---|---|
| Determinismus (`STRATA_DETERMINISTIC=1`, temp 0, denken aus) | 2 Läufe **byte-identisch** (709 Zeichen, 215 Token) |
| MTP vs. ohne MTP (temp 0, deterministisch) | **nicht identisch** (215 vs. 306 Token) — Spekulation verändert den Tokenstrom, wie dokumentiert |
| Soak 128K-Config: 12 × (4K- + 16K-Prefill + Decode) = 24 Requests | **0 Failures**, 0 GPU-Faults, max. Junction **84 °C**, max. mem 71 °C, 128–140 W |
| Registry-Lab (sechs Gates: load/chat/reasoning/tools/context/speed) | **bestanden** (Runde 1): decode 72,2 tok/s, prefill 672 tok/s, Kontext 106.264 Token, Code 58213 gefunden |
| Thermal-Guard | durchgehend < 92 °C, keine Cap-Absenkung nötig |
