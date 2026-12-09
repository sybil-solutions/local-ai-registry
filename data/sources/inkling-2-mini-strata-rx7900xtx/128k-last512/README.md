# Inkling-2-Mini SQ-20 on one RX 7900 XTX — source-built engine with the prefill-last512 schedule

Inkling-2-Mini in Strata's native SQ-20 pack on one RX 7900 XTX 24 GB (gfx1100), served by the Inkling engine
**built from Strata's source at commit `209be8e612f987e3f1ccb76f74e2dd16368106eb`** (inkling2 0.1.74) with the
**prefill-last512 scheduling patch** (`prefill-last512.patch` in this folder): one slot, 128K context, fp16 KV,
DFlash 2 drafter, GPU vision reader, all 3,072 experts (14.62 GiB) in VRAM, and a **`--chunk 2048` prefill whose
step schedule keeps the chunk-512 tail**.

No quality trade is claimed or observed: on every probe below the patched build's output is **bit-identical** to
the shipped chunk-512 recipe (same SQ-20 pack, same fp16 KV, same drafter, same kernels for the tail).

## Why a patch at all

The HIP prefill runs in steps of `--chunk` rows; attention and the MoE/MLP use the whole step. With 512-row
steps each expert sees ~32 rows and the grouped-MoE kernels run at 12–14 TFLOPS (~17–19 % of the measured FP16
peak), while bigger steps make the MoE batch efficient — but they also change the **last** step: the 512 schedule
processes the remainder `len % 512` (or 512) as a small tail (B<64 → a different attention kernel), a bigger
chunk as one large tail (B≥64). That tail-kernel difference changes the last prompt tokens, and a long-context
greedy answer can diverge from there. The patch only changes the step schedule in `ink_serve.h`: every prefill
step before the tail is a multiple of 512, and the final step keeps exactly the 512-schedule tail size, so the
tail hits the same kernels. `STRATA_INK_PREFILL_LAST512=1` enables it; default behaviour is unchanged.

## Numbers (RX 7900 XTX, one slot, fp16 KV, DFlash 2, LACT 320 W / -160 mV / MCLK 1300)

| | chunk 512 (shipped recipe) | **chunk 2048 + prefill-last512** | |
|---|---:|---:|---:|
| decode, short | 110.95 tok/s | 110.86 tok/s | ±0 |
| prefill 4K cold | 2,680 tok/s | **3,410 tok/s** | **+27 %** |
| prefill 32K cold | 2,701 tok/s | **3,493 tok/s** | **+29 %** |
| prefill 97.7K cold | 1,963 tok/s | **2,384 tok/s** | **+21.5 %** |
| decode after 97.7K | 71.3 tok/s | 75.2 tok/s | — |

## Exactness evidence (patched build vs. the same build with chunk 512)

- **Per-row hashes** (`STRATA_INK_HASH=1`, all 196 visit slots of `cur` before MoE, `mlpin`, router logits and
  `cur` at the end of the visit) at positions 2,017 / 2,835 (2.8K prompt) and 90,000 / 92,000 / 93,000 / 94,700 /
  94,719 / 94,730 / 94,734 (94,736-token prompt): **identical**.
- **Panel** of 10 fixed prompts (T=0): content and reasoning **10/10 bit-identical**.
- **Needles** at 66K / 111K / 125K / 128.2K: identical, exact answers.
- **Long generation** (94,763-token prompt, 300 tokens): content **and** reasoning identical.
- **Tools** round trip: the model calls the tool, receives the result and quotes the code.
- Limit: `--chunk 3072/4096` with this patch are **not** bit-identical (the tail MLP differs); 2048 is the
  maximum exact chunk without the larger attention/MLP refactor.

Raw material: `probe-chunk512.json` / `probe-last512.json` (panel + needles), `prefill-last512.patch`
(feature, sha256 in the launch), `debug-hash-step-log.patch` (the two diagnostics used to locate the tail
kernel, inert without env), `bench.txt`.

## Host state and caveats

ROCm 10.x, kernel 7.2.15; LACT profile 320 W / -160 mV / MCLK 1300 applied by the `strata-inkling` process rule
(the numbers include it; MCLK 1400 is optional and not part of the launch). Stay at 128K: a 256K prefill crash on
gfx1100 is open upstream (Niko1221/Strata #6835). Pins: SQ-20 and Vision v2 from
`strata-engine/Inkling-2-Mini-Strata@5623ceb47d7a01db827460ce1c23e7818a75661b`, DFlash 2 drafter
`strata-engine/Inkling-2-Mini-DFlash2@04ecd36faef74e696f0a7b6b3c119264442a6234`, engine source
`Niko1221/Strata@209be8e612f987e3f1ccb76f74e2dd16368106eb`.
