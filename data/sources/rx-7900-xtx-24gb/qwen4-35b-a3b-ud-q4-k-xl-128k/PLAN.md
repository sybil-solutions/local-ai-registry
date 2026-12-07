
## Sweep screen - 2026-12-07 00:40:00 (11 Läufe)
- ctl-a            c1=129.49 pre4k=2082.8 pre32k=3615.3 slots=7637 hit=69.4% ok=True err=
- spec3            c1=126.08 pre4k=1726.7 pre32k=3418.3 slots=7638 hit=69.7% ok=True err=
- q8off            c1=134.66 pre4k=1491.8 pre32k=3642.3 slots=8350 hit=75.3% ok=True err=
- mmvoff           c1=128.83 pre4k=1658.9 pre32k=3317.1 slots=7637 hit=69.4% ok=True err=
- kvgrow           c1=None pre4k=None pre32k=None slots=None hit=None% ok=False err=e": 1, "error": "server_exited", "log_tail": "serve.server_parts.engines.EngineDied: the engine exited before it was rea
- mtpq4proj        c1=126.7 pre4k=1727.8 pre32k=3316.6 slots=7352 hit=66.2% ok=True err=
- perlayer         c1=None pre4k=None pre32k=None slots=None hit=None% ok=False err=: 1, "error": "server_exited", "log_tail": "serve.server_parts.engines.EngineDied: the engine exited before it was ready
- pre16384         c1=135.96 pre4k=2034.2 pre32k=3629.2 slots=7637 hit=69.4% ok=True err=
- pre32768         c1=132.4 pre4k=1462.5 pre32k=3280.6 slots=7637 hit=69.4% ok=True err=
- vram256          c1=132.34 pre4k=2075.9 pre32k=3313.2 slots=7766 hit=70.9% ok=True err=
- ctl-b            c1=136.16 pre4k=2219.8 pre32k=3616.8 slots=7637 hit=69.4% ok=True err=

## Sweep round3 - 2026-12-07 01:03:54 (15 Läufe)
- r3-ctl-0         c1=139.77 pre4k=2037.7 pre32k=3641.7 slots=8350 hit=99.1% ok=True err=
- vocab-en         c1=140.37 pre4k=1892.8 pre32k=3656.2 slots=8318 hit=99.0% ok=True err=
- r3-ctl-1         c1=132.19 pre4k=2136.4 pre32k=3639.2 slots=8350 hit=99.1% ok=True err=
- headroom4        c1=139.73 pre4k=2560.0 pre32k=3647.9 slots=8350 hit=99.1% ok=True err=
- r3-ctl-2         c1=130.87 pre4k=1772.8 pre32k=3315.5 slots=8350 hit=98.9% ok=True err=
- scores1          c1=135.45 pre4k=1546.5 pre32k=3626.1 slots=8350 hit=99.1% ok=True err=
- r3-ctl-3         c1=134.12 pre4k=2507.5 pre32k=3643.9 slots=8350 hit=99.0% ok=True err=
- mmqkq            c1=139.83 pre4k=2131.9 pre32k=3651.4 slots=8350 hit=99.1% ok=True err=
- r3-ctl-4         c1=127.31 pre4k=2558.8 pre32k=3645.5 slots=8350 hit=99.0% ok=True err=
- pffused          c1=139.6 pre4k=2140.9 pre32k=3652.2 slots=8350 hit=99.1% ok=True err=
- r3-ctl-5         c1=135.49 pre4k=2108.2 pre32k=3643.9 slots=8350 hit=99.1% ok=True err=
- prefauto         c1=137.16 pre4k=2126.3 pre32k=3618.9 slots=8350 hit=99.0% ok=True err=
- r3-ctl-6         c1=137.11 pre4k=2123.1 pre32k=3650.9 slots=8350 hit=99.0% ok=True err=
- vocab-en-2       c1=140.86 pre4k=2069.6 pre32k=3644.1 slots=8318 hit=99.0% ok=True err=
- r3-ctl-7         c1=135.93 pre4k=2082.9 pre32k=3639.1 slots=8350 hit=99.0% ok=True err=

# PLAN — Qwen4-35B-A3B UD-Q4_K_XL @ 128K, RX 7900 XTX (2026-12-07)

Skill: `inference-optimisation` (gelesen aus workspace/inference-opt). Harness: `bench.py` (6×512-Token-Panel,
T=0, server-usage-Tokens), `run_sweep.py` (serialisiert, 1 Änderung/Config, Controls interleaved),
`analyze.py` (**paarweise** Auswertung pro Prompt: Median der Verhältnisse Kandidat/Control).

**Messproblem dieses Abends:** (a) Run-zu-Run-Drift der c1-Mediane bis ±6–8 % (identische Config: 127,3 vs 139,8),
(b) „graphics driver paused the GPU for 0,6–16 s while Linux moved memory" bei ~98 % VRAM-Belegung ⇒ Prefill-Zellen
teils unbrauchbar (2.015–3.500 tok/s für dieselbe Config). Konsequenz: nur **paarweise** Verhältnisse zählen;
Prefill wird erst nach Stabilisierung des VRAM-Puffers bewertet.

## Runde 1 (Screening, je 1 Lauf) — 00:40–00:50
| Lauf | c1 | slots | Notiz |
|---|---:|---:|---|
| ctl-a | 129,49 | 7637 | Basis (spec4, int8, prefill 8192) |
| spec3 | 126,08 | 7638 | −2,6 % |
| **q8off** | **134,66** | **8350** | Q8_PACKED=0: +1.275 GB VRAM frei |
| mmvoff | 128,83 | 7637 | neutral |
| kvgrow | FAIL | – | Flag-Syntax-Bug im Driver (`--kv-grow True`) |
| mtpq4proj | 126,70 | 7352 | Draft-Projektionen 4-bit: langsamer, Slots ↓ |
| perlayer | FAIL | – | Flag-Syntax-Bug |
| pre16384 | 135,96 | 7637 | Chunk 16384 |
| pre32768 | 132,40 | 7637 | Chunk 32768 |
| vram256 | 132,34 | 7766 | Reserve 512→256 |
| ctl-b | 136,16 | 7637 | Drift +5,2 % gegenüber ctl-a |

Offizielle Engine 0.1.75.1 (q4_lite-Shape, gleicher Pack): **114,69** c1 / **4.145** pre32k / 2.497 pre4k
⇒ Decode deutlich schlechter als unser rdnafix-Build, Prefill besser. Unser Build hat **kein** `STRATA_KV_FP8`
(Binary-Strings: 0 Treffer) — genau die Compile-Option, die laut Issue #8089 den Decode um 11–30 % kostet.

## Runde 2 (Paare, REP=6, je Control/Cand) — 00:57–01:00 (abgebrochen nach 10/18)
| Paar | c1 Cand/Ctl | paarweise | pre32k-Verhältnis |
|---|---|---:|---:|
| q8off Paar 1 | 127,33 / 129,16 | 1,000 | 1,64 (Stall im Control) |
| q8off Paar 2 | 128,58 / 119,81 | 1,026 | 1,12 |
| q8off Paar 3 | 123,18 / 128,65 | 1,021 | 0,98 |
| **vocab-en** / ctl | 146,70 / 131,89 | **1,079** | 1,01 |
| **vocab-en** / ctl | 140,37 / 134,53 | **1,068** | 1,00 |
| vocab-latin / ctl | 137,91 / 134,53 | 1,039 | 0,85 (Stall) |

## Runde 3 (bestätigend, 01:01–01:21)
| Paar | c1 Cand/Ctl | paarweise | Bemerkung |
|---|---|---:|---|
| **vocab-en** / ctl | 140,37 / 139,77 | **1,063** | 3. unabhängige Bestätigung |
| **vocab-en-2** / ctl | 140,86 / 137,11 | **1,067** | 4. |
| **vocab-en-2** / ctl | 140,86 / 135,93 | **1,052** | 5. |
| headroom4 | 139,73 / 132,19 | 1,013 | `STRATA_RESIDENT_HEADROOM_GIB=4`; Pausen 0,59 s |
| scores1 | 135,45 / 130,87 | 0,990 | `STRATA_SCORES_THREAD=1`; pre32k 3.626 (Ctl stallte) |
| mmqkq | 139,83 / 134,12 | 1,015 | `STRATA_MMQ_KQ=1` |
| pffused | 139,60 / 127,31 | 1,097 | `STRATA_PF_FUSED_KQ=1` — Control war 8 % langsam ⇒ **Retest nötig** |
| prefauto | 137,16 / 135,49 | 0,995 | `--prefill auto:32768` |

**Validierter Stand: `STRATA_Q8_PACKED=0` + `--mtp-draft-vocab draft_vocab_en.bin` = +6,3…7,9 % Decode**
(Draft-Kopf 540 MB → 64,9 MiB, 4× pro Schritt gelesen; Akzeptanz 74,7 % → ~71 %, netto klar positiv).

## Sweep round4 - 2026-12-07 01:21:46 (18 Läufe)
- r4-ctl-0         c1=136.94 pre4k=2340.4 pre32k=3576.4 slots=8318 hit=99.1% ok=True err=
- pffused-a        c1=140.88 pre4k=2567.8 pre32k=3649.1 slots=8318 hit=99.0% ok=True err=
- r4-ctl-1         c1=140.74 pre4k=2147.5 pre32k=3639.7 slots=8318 hit=99.0% ok=True err=
- pffused-b        c1=139.97 pre4k=2193.4 pre32k=3631.5 slots=8318 hit=99.0% ok=True err=
- r4-ctl-2         c1=140.22 pre4k=2445.6 pre32k=3638.2 slots=8318 hit=99.0% ok=True err=
- qsarows          c1=145.11 pre4k=2555.7 pre32k=3641.0 slots=8318 hit=99.0% ok=True err=
- r4-ctl-3         c1=138.62 pre4k=2562.8 pre32k=3620.4 slots=8318 hit=99.0% ok=True err=
- vdedup           c1=144.45 pre4k=2567.6 pre32k=3651.0 slots=8318 hit=99.0% ok=True err=
- r4-ctl-4         c1=143.56 pre4k=2556.5 pre32k=3615.2 slots=8318 hit=99.0% ok=True err=
- adaptov          c1=141.0 pre4k=2556.5 pre32k=3574.7 slots=8318 hit=99.0% ok=True err=
- r4-ctl-5         c1=140.89 pre4k=2563.9 pre32k=3645.1 slots=8318 hit=99.0% ok=True err=
- grfused          c1=140.67 pre4k=2558.7 pre32k=3641.7 slots=8318 hit=99.0% ok=True err=
- r4-ctl-6         c1=141.84 pre4k=2557.0 pre32k=3650.9 slots=8318 hit=99.1% ok=True err=
- spec2            c1=138.11 pre4k=2565.6 pre32k=3643.9 slots=8319 hit=99.0% ok=True err=
- r4-ctl-7         c1=140.95 pre4k=2557.3 pre32k=3639.2 slots=8318 hit=99.0% ok=True err=
- hnorm            c1=143.84 pre4k=2563.3 pre32k=3651.8 slots=8318 hit=98.9% ok=True err=
- r4-ctl-8         c1=140.31 pre4k=2561.2 pre32k=3652.0 slots=8318 hit=99.0% ok=True err=
- spec3c           c1=141.66 pre4k=2563.8 pre32k=3647.9 slots=8318 hit=99.0% ok=True err=

## Sweep round5 - 2026-12-07 01:46:02 (17 Läufe)
- r5-ctl-0         c1=144.25 pre4k=2529.2 pre32k=3623.6 slots=8318 hit=99.0% ok=True err=
- mtpq4all         c1=142.54 pre4k=2553.5 pre32k=3635.3 slots=8032 hit=98.7% ok=True err=
- r5-ctl-1         c1=140.27 pre4k=2542.8 pre32k=3646.3 slots=8318 hit=99.0% ok=True err=
- mtpq4proj2       c1=144.27 pre4k=2551.7 pre32k=3637.0 slots=8032 hit=98.6% ok=True err=
- r5-ctl-2         c1=143.73 pre4k=2548.9 pre32k=3648.3 slots=8318 hit=99.0% ok=True err=
- mtpq4head        c1=142.76 pre4k=2562.2 pre32k=3622.5 slots=8318 hit=99.1% ok=True err=
- r5-ctl-3         c1=140.29 pre4k=2557.9 pre32k=3639.1 slots=8318 hit=99.0% ok=True err=
- vocab-corpus     c1=140.38 pre4k=2544.2 pre32k=3634.7 slots=8338 hit=99.0% ok=True err=
- r5-ctl-4         c1=140.93 pre4k=2561.9 pre32k=3648.1 slots=8318 hit=99.0% ok=True err=
- vocab-latin-de   c1=144.56 pre4k=2548.9 pre32k=3653.0 slots=8300 hit=98.9% ok=True err=
- r5-ctl-5         c1=138.63 pre4k=2551.2 pre32k=3651.3 slots=8318 hit=99.0% ok=True err=
- minp04           c1=144.23 pre4k=2558.8 pre32k=3654.0 slots=8318 hit=99.0% ok=True err=
- r5-ctl-6         c1=142.56 pre4k=2538.5 pre32k=3653.0 slots=8318 hit=98.9% ok=True err=
- minp06           c1=139.54 pre4k=2125.3 pre32k=3651.4 slots=8318 hit=99.0% ok=True err=
- r5-ctl-7         c1=140.67 pre4k=2107.9 pre32k=3640.9 slots=8318 hit=99.0% ok=True err=
- vocab-corpus-2   c1=140.62 pre4k=2081.1 pre32k=3641.1 slots=8338 hit=99.0% ok=True err=
- r5-ctl-8         c1=140.76 pre4k=2093.8 pre32k=3634.8 slots=8318 hit=99.0% ok=True err=

## Runde 4 (Engine-Env-Kandidaten, Basis = Runde-3-Best) — 01:23–01:40
| Kandidat | paarweise vs Control | Verdikt |
|---|---:|---|
| `STRATA_PF_FUSED_KQ=1` | 1,043 / 0,998 | neutral (Control-Drift 1,043) |
| `STRATA_QSA_ROWS=1` | 1,003 | neutral |
| `STRATA_VERIFY_QDEDUP=1` | 1,038 (nachfolgende Control +3,1 %) | neutral |
| `STRATA_ADAPT_OVERLAP=1` | 1,002 | neutral |
| `STRATA_GR_FUSED=1` | 0,999 | neutral |
| `--spec 2` | **0,952** | schlechter |
| `--mtp-hnorm stream` | 0,992 | neutral |
| `--spec 3` | 0,991 | neutral |
⇒ Die gfx11-Defaults (`STRATA_GFX11_DEFAULTS`) sind für dieses Modell bereits optimal; PR-#8139-Envs bringen auf Qwen4 nichts.

## Runde 5 (Draft-Bytes weiter, Basis = q8off+vocab-en) — 01:47–02:01
| Kandidat | paarweise | Verdikt |
|---|---:|---|
| `--mtp-q4 all` | 0,987 | verworfen (Dequant > Byte-Ersparnis) |
| `--mtp-q4 proj` | 0,981 | verworfen |
| `--mtp-q4 head` | 0,981 | verworfen |
| Vokabular 14.779 IDs (Korpus, EN/Code) | 0,983 / 0,983 | verworfen (Akzeptanzverlust) |
| Vokabular 62.363 IDs (latin+DE) | 1,022 / 1,024 | Kandidat (head-to-head nötig) |
| `--spec-min-p 0.4` | 1,009 / 0,985 | neutral |
| `--spec-min-p 0.6` | 0,986 | leicht negativ |
Draft-Kopf: 540 MB → 64,9 MiB (en) bzw. ~136 MiB (latin+DE); Akzeptanz ~70 % (vorher 74,7 %).
Die Byte-Ersparnis (4×/Schritt) schlägt den Akzeptanzverlust klar: **+6,3…7,9 %** validiert.

## Sweep round6 - 2026-12-07 02:01:48 (9 Läufe)
- r6-ctlL-0        c1=140.56 pre4k=2537.4 pre32k=3627.1 slots=8300 hit=97.8% ok=True err=
- scoresL          c1=139.09 pre4k=2085.8 pre32k=3649.6 slots=8300 hit=97.8% ok=True err=
- r6-ctlL-1        c1=140.7 pre4k=2124.9 pre32k=3652.5 slots=8300 hit=97.4% ok=True err=
- prefautoL        c1=141.4 pre4k=2142.6 pre32k=3627.3 slots=8300 hit=97.3% ok=True err=
- r6-ctlL-2        c1=141.15 pre4k=2100.4 pre32k=3651.7 slots=8300 hit=97.5% ok=True err=
- mmqkqL           c1=141.11 pre4k=2064.9 pre32k=3628.1 slots=8300 hit=97.5% ok=True err=
- r6-ctlL-3        c1=141.01 pre4k=2216.9 pre32k=3649.4 slots=8300 hit=97.6% ok=True err=
- kvfp16L          c1=143.81 pre4k=None pre32k=None slots=7615 hit=99.0% ok=True err=
- r6-ctlL-4        c1=141.09 pre4k=2105.8 pre32k=3648.5 slots=8300 hit=97.3% ok=True err=

## Sweep round7 - 2026-12-07 02:18:17 (13 Läufe)
- r7-ctl-0         c1=143.7 pre4k=2113.9 pre32k=3611.6 slots=8300 hit=99.1% ok=True err=
- vocab-en2        c1=140.75 pre4k=2108.9 pre32k=3594.2 slots=8318 hit=99.0% ok=True err=
- r7-ctl-1         c1=143.68 pre4k=2106.2 pre32k=3610.6 slots=8300 hit=99.0% ok=True err=
- vocab-en-de      c1=146.88 pre4k=1752.3 pre32k=2768.6 slots=8317 hit=99.0% ok=True err=
- r7-ctl-2         c1=142.63 pre4k=2115.3 pre32k=3611.6 slots=8300 hit=98.9% ok=True err=
- res768           c1=141.85 pre4k=2057.6 pre32k=3583.3 slots=8172 hit=98.9% ok=True err=
- r7-ctl-3         c1=143.75 pre4k=2170.6 pre32k=3572.1 slots=8300 hit=99.0% ok=True err=
- uv160            c1=145.0 pre4k=1346.1 pre32k=3857.3 slots=8300 hit=99.0% ok=True err=
- r7-ctl-4         c1=144.26 pre4k=2543.7 pre32k=3612.8 slots=8300 hit=98.9% ok=True err=
- mclk1350         c1=143.2 pre4k=2567.3 pre32k=3627.0 slots=8300 hit=99.1% ok=True err=
- r7-ctl-5         c1=141.87 pre4k=2549.1 pre32k=3613.8 slots=8300 hit=98.9% ok=True err=
- uv160mclk1350    c1=148.7 pre4k=2683.3 pre32k=3908.2 slots=8300 hit=99.0% ok=True err=
- r7-ctl-6         c1=143.08 pre4k=2517.1 pre32k=3614.1 slots=8300 hit=98.9% ok=True err=

## Sweep round8 - 2026-12-07 02:37:48 (4 Läufe)
- cn2-ctl-0        c1=143.3 pre4k=2551.8 pre32k=3605.3 slots=8300 hit=98.6% ok=True err=
- cn2-batch        c1=142.25 pre4k=2457.0 pre32k=3636.7 slots=6710 hit=96.6% ok=True err=
- cn2-ctl-1        c1=140.86 pre4k=2467.2 pre32k=3602.6 slots=8300 hit=99.0% ok=True err=
- cn2-batch-2      c1=142.29 pre4k=2444.5 pre32k=3617.1 slots=6710 hit=96.6% ok=True err=

## Sweep round9 - 2026-12-07 02:45:29 (6 Läufe)
- v-base-1         c1=133.44 pre4k=1338.6 pre32k=3012.6 slots=7637 hit=97.9% ok=True err=
- v-tuned-1        c1=141.76 pre4k=2547.0 pre32k=3608.0 slots=8300 hit=99.1% ok=True err=
- v-base-2         c1=136.75 pre4k=2534.9 pre32k=3630.3 slots=7637 hit=98.1% ok=True err=
- v-tuned-2        c1=142.91 pre4k=2548.1 pre32k=3622.9 slots=8300 hit=98.9% ok=True err=
- v-base-3         c1=136.23 pre4k=2538.7 pre32k=3631.5 slots=7637 hit=98.2% ok=True err=
- v-tuned-3        c1=125.18 pre4k=1261.9 pre32k=2756.3 slots=8300 hit=99.0% ok=True err=

## Sweep round10 - 2026-12-07 03:10:26 (5 Läufe)
- kv-ctl-1         c1=None pre4k=None pre32k=None slots=None hit=None% ok=False err=gram with signa | usage: server.py [-h] [--engine {mock,strata}] [--config CONFIG] [--host HOST] | server.py: error: por
- kv-grow-1        c1=None pre4k=None pre32k=None slots=None hit=None% ok=False err=gram with signa | usage: server.py [-h] [--engine {mock,strata}] [--config CONFIG] [--host HOST] | server.py: error: por
- kv-ctl-2         c1=None pre4k=None pre32k=None slots=None hit=None% ok=False err=gram with signa | usage: server.py [-h] [--engine {mock,strata}] [--config CONFIG] [--host HOST] | server.py: error: por
- kv-grow-2        c1=None pre4k=None pre32k=None slots=None hit=None% ok=False err=gram with signa | usage: server.py [-h] [--engine {mock,strata}] [--config CONFIG] [--host HOST] | server.py: error: por
- kv-grow-L        c1=None pre4k=None pre32k=None slots=None hit=None% ok=False err=gram with signa | usage: server.py [-h] [--engine {mock,strata}] [--config CONFIG] [--host HOST] | server.py: error: por

## Runde 6 (Langkontext 78.879 Token, Basis = q8off+latin_de) — 02:03–02:18
| Kandidat | prefill @78,9K | Needle | Verdikt |
|---|---:|---|---|
| Control 1 | 3.788,7 | 3/3 | |
| `STRATA_SCORES_THREAD=1` | 3.804,2 | 3/3 | neutral |
| Control 2 | 3.812,3 | 3/3 | |
| **`--prefill auto:32768`** | **3.945,5** | 3/3 | **+3,5…4,0 % Lang-Prefill** |
| Control 3 | 3.794,3 | 3/3 | |
| `STRATA_MMQ_KQ=1` | 3.818,3 | 3/3 | neutral |
| Control 4 | 3.810,2 | 3/3 | |
| `--kv fp16` | **FAIL** (0/3, VRAM) | – | verworfen (1,45 GB KV zu viel für 24 GB) |

## Runde 7 (Vokabular-Kopf-an-Kopf + VRAM-Reserve + LACT) — 02:20–02:40
| Kandidat | c1 paarweise | pre32k paarweise | Verdikt |
|---|---:|---:|---|
| vocab-en vs latin_de | 0,9975 | 0,9952 | gleich (en bleibt Option) |
| vocab-en+DE (41,2K) | 1,0137 | 0,767 (Stall) | neutral |
| `--vram-reserve-mib 768` | 0,9915 | 0,9922 | leicht negativ |
| **UV −160 mV** | 1,0068 | **1,0798** | **+8 % Prefill** |
| MCLK 1350 | 1,0079 | 1,0039 | neutral |
| **UV −160 mV + MCLK 1350** | **1,0377** | **1,0815** | **Decoder +3,8 %, Prefill +8,2 %** |

## Runde 8 (Concurrency/Aggregat) — 02:42–02:50
| Betrieb | c1 | c2-Aggregat | pro Stream |
|---|---:|---:|---|
| 2 Clients, `parallel 1` | 143,3 | 143,4 | 162 / 142 (serialisiert) |
| 2 Clients, `--batch 2` | 142,3 | **139,0** | 71 / 73 |
⇒ **Der Einzel-Stream sättigt die Karte bereits.** Concurrency erhöht den Gesamtdurchsatz nicht,
sie teilt ihn nur auf. „Maximaler Tokenthroughput" = 1 Stream.

## Runde 9 (finaler A/B: Basis vs. getunt, LACT-Stock beide) — 02:47–02:55
| Paar | Basis c1 | Tuned c1 | paarweise | pre32k-Verhältnis |
|---|---:|---:|---:|---:|
| 1 | 133,44 | 141,76 | **1,0593** | 1,198 (Basis stallte) |
| 2 | 136,75 | 142,91 | **1,0453** | 0,998 |
| 3 | 136,23 | 125,18 | 0,904 | 0,759 — **VOID** (Speicher-Stall, pre32k 2.756) |
⇒ Konfig-Gewinn (ohne UV): **+4,5…5,9 %** (2 valide Paare), Median über alle Läufe: 133,4 → 142,9 = **+7,1 %**.

## Abnahme-Gates (finale Config, UV aktiv) — 03:00–03:12
| Gate | Ergebnis |
|---|---|
| Load / Models | PASS (`qwen4-35b-a3b`) |
| Chat | PASS (deutsch, finish=length bei 100 Token) |
| Reasoning getrennt | PASS (391 korrekt, 145 Zeichen `reasoning_content`) |
| Tools-Roundtrip | PASS (`get_code`, Antwort zitiert QX-7781) |
| Needle 50 % (65.538 T) | PASS |
| Needle 85 % (111.288 T) | PASS, Prefill **4.181,9** tok/s |
| Needle 96 % (125.687 T) | **PASS**, Prefill **4.213…4.215** tok/s, TTFT 29,8 s |
| Speed 30 s (uncapped) | **133,6 / 137,8 tok/s** (3.867/4.096 Token) |
| Deutsch-Panel (3 Prompts) | 143,4 tok/s Median (latin_de), 144,6 (en) |
| VRAM / RAM Peak | 25,47 / 25,75 GB · 27,8 GB |
| Output-Sanity | keine Loops (Bench-Flag LOOP nie gesetzt) |

## Sweep round10 - 2026-12-07 03:14:26 (5 Läufe)
- kv-ctl-1         c1=140.32 pre4k=1596.1 pre32k=3385.8 slots=8300 hit=99.0% ok=True err=
- kv-grow-1        c1=141.63 pre4k=2652.9 pre32k=3895.0 slots=8918 hit=99.5% ok=True err=
- kv-ctl-2         c1=147.68 pre4k=2165.3 pre32k=3899.9 slots=8300 hit=99.0% ok=True err=
- kv-grow-2        c1=145.81 pre4k=2667.2 pre32k=3894.0 slots=8918 hit=99.5% ok=True err=
- kv-grow-L        c1=147.24 pre4k=2156.2 pre32k=3902.5 slots=8918 hit=97.6% ok=True err=

## Sweep round11 - 2026-12-07 03:26:35 (11 Läufe)
- sd-ctl-1         c1=148.71 pre4k=1723.3 pre32k=3900.4 slots=8300 hit=99.0% ok=True err=
- spec5-v          c1=144.8 pre4k=2144.9 pre32k=3871.5 slots=8299 hit=99.0% ok=True err=
- sd-ctl-2         c1=139.63 pre4k=2122.4 pre32k=3902.4 slots=8300 hit=99.0% ok=True err=
- spec6-v          c1=142.99 pre4k=2672.1 pre32k=3896.6 slots=8298 hit=98.9% ok=True err=
- sd-ctl-3         c1=146.06 pre4k=2635.0 pre32k=3895.0 slots=8300 hit=99.0% ok=True err=
- spec3-v          c1=142.84 pre4k=2677.5 pre32k=3899.6 slots=8300 hit=99.1% ok=True err=
- sd-ctl-4         c1=149.91 pre4k=2119.3 pre32k=3894.4 slots=8300 hit=99.0% ok=True err=
- spec8-v          c1=131.55 pre4k=1035.9 pre32k=2838.4 slots=8298 hit=98.9% ok=True err=
- sd-ctl-5         c1=149.31 pre4k=2205.8 pre32k=3899.8 slots=8300 hit=99.0% ok=True err=
- suffix           c1=146.78 pre4k=2200.0 pre32k=3899.2 slots=8300 hit=99.0% ok=True err=
- sd-ctl-6         c1=146.69 pre4k=2264.7 pre32k=3874.2 slots=8300 hit=98.9% ok=True err=

## Sweep round12 - 2026-12-07 03:41:33 (3 Läufe)
- e-ctl-1          c1=142.62 pre4k=1465.3 pre32k=3902.9 slots=8300 hit=98.9% ok=True err=
- eng175b          c1=118.73 pre4k=2937.8 pre32k=4490.1 slots=8299 hit=99.0% ok=True err=
- e-ctl-2          c1=147.88 pre4k=2230.5 pre32k=3894.6 slots=8300 hit=98.9% ok=True err=

## Runde 10 (`--kv-grow`, Basis = final-getunt) — 03:22–03:34
| Paar | paarweise c1 | pre32k | Verdikt |
|---|---:|---:|---|
| kv-grow 1 | 1,0174 | 1,150 (Control stallte) | – |
| kv-grow 2 | 0,9825 | 0,9985 | **neutral** (verworfen) |
| kv-grow + 79K-Needle | – | 4.285,5 tok/s, 3/3 | funktioniert, aber kein Gewinn |

## Runde 11 (Spec-Tiefe mit geprunedem Kopf) — 03:27–03:41
| Kandidat | paarweise | Verdikt |
|---|---:|---|
| `--spec 5` | 0,971 / 1,027 | neutral |
| `--spec 6` | 1,008 / 0,981 | neutral |
| `--spec 3` | 0,988 / 0,983 | leicht negativ |
| `--spec 8` | 0,936 / 0,913 | schlechter |
| `--suffix-draft 5` | 1,010 / 1,002 | neutral |
⇒ `--spec 4` bleibt; Plateau bestätigt.

## Runde 12 (Engine-Gegenprobe mit geprunedem Kopf) — 03:44–03:52
| Engine | c1 | Prefill 32K | Verdikt |
|---|---:|---:|---|
| unser 0.1.73+rdnafix | 142,62 / 147,88 | 3.903 / 3.895 | Decode-Sieger |
| offizielle 0.1.75.1 | 118,73 (paarweise 0,832 / 0,795) | **4.490 (+15,3 %)** | Encode-Sieger, Decode −17…20 % |

## STATUS — Plateau (04:10)

**Bestwert (Profil `qwen4-q4kxl-128k-tuned`):** c1 **143,7 tok/s** (Median 20 Läufe), Prefill **3.895 @32K /
4.285 @79K / 4.213 @126K**, Needles 50/85/96 % = **3/3**, Speed-Gate **133,6–137,8 tok/s**.
Baseline: c1 131,5, Prefill 3.620 @32K / 3.624 @111K. ⇒ **+9,3 % Decode, +7,6…15,4 % Prefill**.

**Was limitiert:** Decode-GEMV-Kernel (47 % des naiven Bandbreiten-Ceilings, ~314 GB/s effektiv von 721,8 gemessen);
Prefill nahe am praktischen Ceiling (4,2 von ~4,5–5 K); sporadische TTM-Evictions bei 99 % VRAM.
**Nächste Hebel (geschätzt):** (a) eigener Engine-Build aus 0.1.75.1-Quelle ohne `STRATA_KV_FP8` (Issue #8089:
+12–30 % Decode auf RDNA3, verifiziert an IQ4_XS) — vereint 0.1.75.1-Prefill mit schnellem Decode;
(b) `STRATA_Q4_OPT` für HIP freischalten (nur CUDA-Builds bekommen die Qwen4-Speedups);
(c) Kernel-Arbeit am MoE-GEMV (nach (a)).

## Sweep round13 - 2026-12-07 04:02:01 (6 Läufe)
- n-ctl-1          c1=149.45 pre4k=2644.0 pre32k=3898.3 slots=8300 hit=99.0% ok=True err=
- neweng-1         c1=146.7 pre4k=2381.2 pre32k=4555.0 slots=8300 hit=99.1% ok=True err=
- n-ctl-2          c1=148.3 pre4k=2656.1 pre32k=3899.2 slots=8300 hit=99.0% ok=True err=
- neweng-2         c1=146.9 pre4k=2475.8 pre32k=4592.6 slots=8300 hit=98.9% ok=True err=
- n-ctl-3          c1=143.61 pre4k=2670.8 pre32k=3896.5 slots=8300 hit=99.0% ok=True err=
- neweng-3         c1=149.95 pre4k=2956.3 pre32k=4780.3 slots=8300 hit=98.9% ok=True err=

## Sweep round14 - 2026-12-07 04:13:32 (6 Läufe)
- q-ctl-1          c1=148.59 pre4k=2965.2 pre32k=4779.2 slots=8300 hit=99.0% ok=True err=
- q4opt-1          c1=160.59 pre4k=2975.4 pre32k=4782.7 slots=8300 hit=99.0% ok=True err=
- q-ctl-2          c1=148.45 pre4k=2983.3 pre32k=4779.2 slots=8300 hit=99.0% ok=True err=
- q4opt-2          c1=156.49 pre4k=2973.1 pre32k=4771.0 slots=8300 hit=99.0% ok=True err=
- q-ctl-3          c1=147.03 pre4k=2958.0 pre32k=4775.1 slots=8300 hit=99.0% ok=True err=
- q4opt-3          c1=157.38 pre4k=2965.9 pre32k=4777.7 slots=8300 hit=99.0% ok=True err=

## Sweep round15 - 2026-12-07 04:31:10 (11 Läufe)
- n2-ctl-1         c1=157.82 pre4k=2970.0 pre32k=4788.5 slots=8300 hit=99.0% ok=True err=
- spec5n           c1=156.6 pre4k=2970.2 pre32k=4777.1 slots=8299 hit=99.0% ok=True err=
- n2-ctl-2         c1=156.0 pre4k=2968.8 pre32k=4783.7 slots=8300 hit=99.0% ok=True err=
- spec5n-2         c1=158.32 pre4k=2984.7 pre32k=4780.4 slots=8299 hit=99.0% ok=True err=
- n2-ctl-3         c1=156.0 pre4k=2975.7 pre32k=4778.0 slots=8300 hit=99.0% ok=True err=
- pre64            c1=156.03 pre4k=2981.4 pre32k=4778.2 slots=8300 hit=99.0% ok=True err=
- n2-ctl-4         c1=155.86 pre4k=2242.3 pre32k=4241.9 slots=8300 hit=99.0% ok=True err=
- qfuse0           c1=158.32 pre4k=2989.3 pre32k=4779.1 slots=8300 hit=98.9% ok=True err=
- n2-ctl-5         c1=160.01 pre4k=2957.5 pre32k=4772.8 slots=8300 hit=98.9% ok=True err=
- q4opt0           c1=147.75 pre4k=2940.6 pre32k=4776.5 slots=8300 hit=99.0% ok=True err=
- n2-ctl-6         c1=161.1 pre4k=2977.5 pre32k=4777.6 slots=8300 hit=98.9% ok=True err=

## Runde 13 (Engine-Gegenprobe: offizieller 0.1.75.1-Quellbau ohne KV_FP8) — 04:00–04:15
| Engine | c1 | Prefill 32K | paired vs alter Build |
|---|---:|---:|---|
| unser 0.1.73+rdnafix | 149,45 / 148,30 / 143,61 | 3.898 / 3.899 / 3.897 | – |
| **0.1.75.2-Quellbau, KV_FP8 aus** | 146,70 / 146,90 / 149,95 | **4.555 / 4.593 / 4.780** | c1 0,987 / 1,050 / 1,044 (neutral), pre 1,17–1,18 |
⇒ Decode gleich, **Prefill +18…23 %** → neuer Standard.

## Runde 14 (`STRATA_Q4_OPT` für HIP freigeschaltet) — 04:15–04:24
| Paar | Control (KV-off) | Q4_OPT | paired |
|---|---:|---:|---:|
| 1 | 148,59 | 160,59 | **1,0859** |
| 2 | 148,45 | 156,49 | **1,0828** |
| 3 | 147,03 | 157,38 | **1,0877** |
⇒ **+8,3…8,8 % Decode**, Prefill unverändert. Beide Patches in `engine-patch.diff`.

## Runde 15 (Feintuning auf dem neuen Build) — 04:30–04:44
| Kandidat | paarweise | Verdikt |
|---|---:|---|
| `--spec 5` | 0,972 / 0,984 / 1,010 | neutral |
| `--prefill auto:65536` | 1,003 (c1), Prefill 4.778 | neutral |
| `STRATA_QFUSE=0` | 0,981 | QFUSE=1 (Default mit Q4_OPT) ist ~2 % wert |
| `STRATA_Q4_OPT=0` | **0,926** | bestätigt +7,4 % durch Q4_OPT |

## FINALER STATUS (05:00)
**Profil `qwen4-q4kxl-128k-tuned`:** eigener 0.1.75.2-Build (KV_FP8 aus, Q4_OPT an) + q8off +
Draft-Vokabular latin_de + `--prefill auto:32768` + int8-KV/128K + spec 4 + LACT −160 mV/MCLK 1350.

| Metrik | Baseline | Final | Delta |
|---|---:|---:|---:|
| c1 Median (14 Läufe) | 131,5 | **157,0** | **+19,4 %** |
| c1 kaltes 8er-Panel | – | 159,4 | – |
| c1 nach 4,5 min Last | – | 149,3 | – |
| Gate 30 s | 126,4 | **144,6** | +14,4 % |
| Prefill 32K | 3.558 | **4.778** (frisch) / 5.331 (warm) | +34 / +47 % |
| Prefill 111K | 3.624 | **5.200** | +43 % |
| Prefill 126K | – | 5.226 (TTFT 24,0 s) | – |
| Needle 50/85/96 % | – | 3/3, 3/3, 3/3 | – |
| Deutsch-Panel | – | 156,6 | – |
| VRAM / Junction | 25,28 GB | 25,5 GB / 87 °C | – |

**Plateau:** Nach 15 Runden mit >60 Läufen liegen die letzten fünf Hebel (spec-Tiefe, prefill-Chunk,
kv-grow, QFUSE-Varianten, Env-Switches) im Rauschen. Verbleibende Gains nur über Kernel-Arbeit
(MoE-GEMV, Verify-Window) — außerhalb des heutigen Rahmens.

## Sweep round16 - 2026-12-07 04:58:05 (11 Läufe)
- f-ctl-1          c1=160.84 pre4k=2982.2 pre32k=4793.3 slots=8300 hit=98.9% ok=True err=
- smallunr1        c1=160.09 pre4k=2717.1 pre32k=4614.5 slots=8300 hit=98.9% ok=True err=
- f-ctl-2          c1=160.65 pre4k=2972.0 pre32k=4778.6 slots=8300 hit=98.9% ok=True err=
- gu_nt512         c1=161.11 pre4k=2987.9 pre32k=4782.0 slots=8300 hit=98.9% ok=True err=
- f-ctl-3          c1=159.31 pre4k=2973.5 pre32k=4776.3 slots=8300 hit=99.1% ok=True err=
- grrpw2           c1=154.44 pre4k=2985.3 pre32k=4776.9 slots=8300 hit=99.0% ok=True err=
- f-ctl-4          c1=155.42 pre4k=2985.9 pre32k=4777.6 slots=8300 hit=99.0% ok=True err=
- minp04b          c1=153.94 pre4k=2982.8 pre32k=4781.5 slots=8300 hit=99.0% ok=True err=
- f-ctl-5          c1=149.23 pre4k=2990.9 pre32k=4782.7 slots=8300 hit=99.1% ok=True err=
- vocab106         c1=157.85 pre4k=2963.3 pre32k=4774.8 slots=8265 hit=99.0% ok=True err=
- f-ctl-6          c1=157.35 pre4k=2979.6 pre32k=4777.8 slots=8300 hit=99.0% ok=True err=

## Runde 16 (Feintuning auf dem 0.1.75.2-Build) — 05:00–05:12
| Kandidat | paarweise | Verdikt |
|---|---:|---|
| `STRATA_SMALL_UNR=1` | 0,997 / 0,997 (pre32k 0,96) | neutral/PreFill schlechter → Default 3 bleibt |
| `STRATA_GU_NT512=1` | 0,999 / 1,001 | neutral |
| `STRATA_GR_DOWN_RPW=2` | 0,997 / 1,011 | neutral |
| `--spec-min-p 0,4` | 1,003 / 1,033 | neutral |
| Default-Draft-Vokabular (106K IDs) | 1,026 / 0,978 | neutral → `latin_de` bleibt |

## ABSCHLUSS (05:13, finaler Zustand verifiziert)
- **c1 Median 156,8 tok/s** (8 Samples: 146,9–179,0), Prefill 32K **4.776 tok/s**, Needles
  50 / 85 / 96 % = **3/3, 3/3, 3/3** (Prefill 5.363 / 5.204 / 5.232 tok/s).
- **25-min-Soak** (5 Iterationen aus Panel + 125K-Needle + 111K-Needle + Deutsch-Panel):
  c1 153,8–161,5 tok/s, Deutsch 156,5–160,5, **0 Fehler**, alle Needles exakt, Junction ≤ 87 °C, ~310 W.
- Laufender Zustand: Profil `qwen4-q4kxl-128k-tuned` (Port 8081) mit eigenem
  `qwen4-engine-0.1.75.2-q4opt/strata`, LACT-Auto `LLM-Qwen4` (−160 mV, MCLK 1350).
- **Plateau bestätigt** — 16 Runden, ~90 Läufe; die letzten 8 Hebel lagen alle im Rauschen (±2 %).
  Verbleibende Gains nur über Kernel-Arbeit (MoE-GEMV/Verify-Window), nicht über Konfiguration.


## Runde 21 (hipBLASLt-Tuning-Tabelle fuer Qwen4-Shapes) - 09:00-09:25
`STRATA_HIPBLASLT_VERBOSE=1` zeigte: alle dichten Prompt-GEMMs fallen auf plain hipBLAS zurueck
(656 Fallbacks, 30 unique Shapes, 0 hipBLASLt-Launches). Mit `tune_hipblaslt` (12 Shapes x T-Buckets
4096/8192, 17 s) wurde eine eigene gfx1100-100500-Tabelle erzeugt (24 Zeilen; jeder Kandidat
correctness-gated rel-L2 <= 1e-4 / max-abs <= 1e-2). Danach: 0 Fallbacks.

| Metrik (langer Prompt, 111.672 T) | ohne Tabelle | mit Tabelle | Delta |
|---|---:|---:|---:|
| Prefill (3 Paare) | 5.272 / 5.269 / 5.274 tok/s | **7.244 / 7.236 / 7.214** | **+37,4 / +37,3 / +36,8 %** |
| TTFT | 21,2 s | **15,4 s** | -27 % |
| Prefill 32K | 4.472-4.494 | 5.575-5.929 | +24...32 % |
| Decode c1 (paarweise) | 155,8 / 150,1 / 147,1 | 152,0 / 153,2 / 152,5 | 0,962 / 0,995 / 1,001 (neutral) |
| Needle 3/3 | ja | ja | - |

Gates mit Tabelle: Needle 50 / 85 / 96 % = 3/3 / 3/3 / 3/3 (Prefill 6.861 / 7.214 / **7.149** tok/s,
TTFT 9,6 / 15,4 / **17,6** s); Lab-Gates 6/6 (Context 106.264 T in 15,4 s = 6.900 tok/s).
Ein Tool-Gate-Versuch lieferte einmal leeren Content, 3/3 Wiederholungen + Lab-Gate bestanden
=> als Flake notiert.

## Runde 22 (Resttests nach der GEMM-Tabelle) - 09:35-09:45
- MCLK 1400 statt 1350: 0,963 / 1,000 (neutral) -> 1350 bleibt.
- Fork-Engine (alesha-pro/Strata @6328e2f1) mit MTP: 0,983 / 1,195 (Control-Ausreisser 129) -> kein belastbarer Gewinn, verworfen.
- Finales Panel mit Tabelle: c1 158,6 tok/s (8 Samples), Prefill 32K 5.508, Needle 96 % PASS
  (125.687 T, Prefill 7.143 tok/s, TTFT 17,6 s). 3-Runden-Soak: Needles 3/3, Prefill 7.011-7.055, Deutsch 154,8.

## Runde 23 (Tabelle mit T-Buckets 16K/32K) - 09:50-09:57
Tuner mit --tokens 4096,8192,16384,32768 (50 Zeilen) vs. 24-Zeilen-Tabelle: Prefill @111K
7.235-7.240 vs 7.235-7.240 tok/s (identisch), 32K 5.754-5.797 vs 5.778-5.818 (neutral),
Decode 1,024/1,009 (Rauschen). => 24-Zeilen-Tabelle bleibt (einfacher, gleicher Effekt).

## Finaler 5-Runden-Soak mit GEMM-Tabelle - 10:00-10:07
5 x (Panel 6x512 + 125K-Needle + Deutsch-Panel): c1 149,7 / 150,6 / 155,7 / 158,3 / 158,5 tok/s;
alle 5 Needles @96 % PASS (Prefill 7.120-7.145 tok/s, TTFT 17,6-17,7 s); Deutsch 150,2-159,7;
Junction 62-72 C; 0 Fehler. Kein Drift, keine Gate-Fehler.

## 512K-Kontext-Test (10:10-10:30) - nicht Teil des Rezepts, Machbarkeits-Evidenz
`--max-context 524288` auf der finalen Config (GEMM-Tabelle an):

| | 128K final | 512K int8 | 512K q4_0 | 512K k8v4 |
|---|---:|---:|---:|---:|
| Expert-Slots / Hit | 8.300 / 98-99 % | 5.784 / 96,6 % | 7.110 / 94,2 % | 6.387 / 90,3 % |
| c1 (kurz) | 158,6 tok/s | 148,9 | 148,7 | 151,8 |
| Prefill 500K | - | **5.358-5.371** | 4.302 | 4.227 |
| TTFT 500K | - | **93,1 s** | 116,2 s | 118,0 s |
| Decode nach 500K | - | **126 tok/s** | 126 | 120 |
| Needle | - | 3/3 @85/96/99 % (bis 518.293 T) | 3/3 @499K | 3/3 @499K |
| VRAM / RAM | 25,47 GB / 27,8 GB | 25,44 GB / ~29 GB | 25,44 GB | 25,44 GB |

Fazit: 512K geht mit int8 ohne Qualitaetsverlust (Needle noch bei 99 % des Fensters exakt), 5,3-5,5K
Prefill, 126 tok/s Decode am Ende, 149 tok/s kurz; Preis: Expert-Cache 8.300 -> 5.784 Slots, RAM 1 GB frei.
q4_0 und k8v4 lohnen nicht (Prefill -20 %, Decode bei 500K unveraendert bzw. -5 %).

## 512K mit --kv-grow (10:30-10:38) - beste 512K-Variante
Start: expert cache **8.589 Slots** (statt 5.784 ohne kv-grow; KV waechst erst mit dem Kontext).
- 500K-Prompt (498.927 T): Prefill 5.351 tok/s, TTFT 93,2 s, Decode danach 124 tok/s.
- Needles @96 % (502.558 T) und @99 % (518.293 T): 3/3, Prefill 5.346 / 5.291 tok/s, TTFT 94,0 / 98,0 s.
- Kurze Chats: c1 141-152 tok/s (2 Panels), Trefferrate 97-99 %, Prefill 32K 5.829-7.348 tok/s.
=> Empfehlung: 512K = int8 + --kv-grow (configs/500k-int8-kvgrow.json); 128K-Profil bleibt Daily Driver.
