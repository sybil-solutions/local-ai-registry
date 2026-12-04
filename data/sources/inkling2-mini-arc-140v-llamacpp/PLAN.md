# PLAN: Inkling-2-Mini on Intel Arc 140V (Core Ultra 7 258V, 32 GB LPDDR5X-8533), llama.cpp Vulkan

Earlier, unledgered starting points: Ora 2.6bpw decoded 8.2 tok/s; a throwaway layout with q2_K experts and q4_K
attention reached 15.9 tok/s; per-format matrix-vector throughput on Xe2 Vulkan (q4_K 75–110 GB/s, q8_0 ~34,
q6_K ~17; expert kernels q2_0 ~35, NVFP4 ~28, IQ2/IQ1 ~15).

Setup for every run: Ora 2.6bpw GGUF, `-c 32768 -ngl 999 --fit off --parallel 1 --jinja`, AC power,
`bench.py` (6 × 512-token decode, temperature 0.6, median), prefill on a ~3.3k-token cold prompt.
`run.sh` samples GPU `act_freq` and throttle reasons every 0.5 s into `gpufreq.csv`; `profile.log` records
the power profile before and after each run. No memory watchdog (reading the container's DRM fdinfo needs
root); the 8.5 GB file leaves ample headroom.

Images: b12888 = `ghcr.io/ggml-org/llama.cpp@sha256:7c03885f…` (rev 713fee7),
b12921 = `ghcr.io/ggml-org/llama.cpp@sha256:ed4391b3…` (rev 08dc1ce).

## 2026-12-02: balanced profile, b12888 vs b12921

| Run | c1 decode (median) | samples | prefill ~3.3k |
|---|---:|---|---:|
| b12888 ctl a | 8.16 | 7.82–8.18 | 126.2 |
| b12888 ctl b | 8.32 | 8.30–8.33 | 126.9 |
| b12921 | 8.34 | 8.22–8.36 | 126.6 |
| b12888 ctl c | 8.27 | 8.26–8.29 | 120.3 |

Verdict: b12921 is within noise of b12888 (+0.3% over the better neighbouring control); no regression either.
First b12921 attempt failed at launch (container name still held by the previous `--rm` container); the stop
command now waits for removal.

GPU clock on balanced: 1950 MHz in 90% of samples, 1800–1900 otherwise, `pl1` (sustained power limit) in 9%.
No drop to ~1350 MHz in ~7-minute runs.

Next: the same three runs on the performance profile (profile switched by hand).

## 2026-12-02: performance profile, b12888 vs b12921

| Run | c1 decode (median) | samples | prefill ~3.3k |
|---|---:|---|---:|
| b12888 ctl a | 8.34 | 8.28–8.35 | 133.0 |
| b12921 | 8.39 | 8.34–8.40 | 122.3 |
| b12888 ctl b | 8.30 | 8.26–8.34 | 123.0 |

GPU clock on performance: 1950 MHz in 97% of samples, no `pl1` (6 `pl2` samples).

Verdict: the power profile is not the lever. Performance removes the `pl1` dips to 1800–1900 MHz but moves
decode ~+1% (8.16–8.34 → 8.30–8.39), inside noise. Decode is not GPU-clock bound here, which fits memory and
per-op dispatch limits. b12921 again within noise of b12888; adopted as the default (newer, no regression).
The earlier 13–14 tok/s Unsloth result is not explained by the profile; a different file is the likelier cause.

## 2026-12-03: mradermacher i1-Q2_K vs Ora (b12921, balanced)

File: `mradermacher/Inkling-2-Mini-i1-GGUF@9de9256b` `Inkling-2-Mini.i1-Q2_K.gguf` (10.86 GB, sha256 68ea0d16… verified).
Header: experts q2_K gate/up + q4_0 down; attention q2_K (output, v: q3_K); output q6_K; token_embd q2_K.
The Unsloth download ran during these runs (bracketed by controls).

| Run | c1 decode (median) | samples | prefill ~3.3k |
|---|---:|---|---:|
| Ora ctl 1 | 8.11 | 8.03–8.14 | 123.4 |
| mradermacher i1-Q2_K | 10.13 | 9.75–10.22 | 131.3 |
| Ora ctl 2 | 8.18 | 8.04–8.20 | 125.3 |

Verdict: +24% over Ora, but well short of the 15.9 tok/s speed test with the same expert formats. The
likely difference is `output.weight`: q6_K here (~0.38 GB/token; q6_K runs at ~17 GB/s on Xe2 per the earlier
table, ~20 ms/token) vs q4_K in the speed test. Next lever: requantize only `output.weight` to q4_K
(`llama-quantize --allow-requantize`), then the q2_K/q3_K attention to q4_K. Quality not yet measured;
2-bit attention is a real quality risk.

Downloaded, not yet benchmarked: `unsloth/Inkling-2-Mini-GGUF@8078d149` `Inkling-2-Mini-UD-Q4_K_M.gguf`
(16.61 GB, sha256 78fcedcf… verified) in `~/models/Inkling-2-Mini-GGUF-8078d149/`. Header: NVFP4 experts
(layers 0–19), q5_K/q8_0 (20–23), q8_0 attention and output. Config ready: `configs/unsloth-q4km.json`,
run as `./run.sh unsloth-q4km ora-ctl-3`. Needs ~17.5 GB: stop other GPU servers first.

## 2026-12-03: Unsloth UD-Q4_K_M, and mradermacher with output.weight → q4_K (b12921, balanced)

`mrad-outq4k`: `llama quantize --allow-requantize --tensor-type-file` with every tensor mapped to its current
type except `output.weight` q6_K → q4_K (exactly 1 tensor converted, the rest copied; 10.74 GB). Map and
logs in `~/models/inkling-mrad-outq4k/`.

| Run | c1 decode (median) | samples | prefill ~3.3k |
|---|---:|---|---:|
| Unsloth UD-Q4_K_M | 7.13 | 6.99–7.15 | 107.0 |
| Ora ctl 3 | 8.39 | 8.33–8.46 | |
| mradermacher i1-Q2_K ctl b | 10.46 | 10.31–10.62 | |
| **mradermacher, output q4_K** | **12.96** | 12.76–13.04 | |
| mradermacher i1-Q2_K ctl c | 10.36 | 10.24–10.40 | 122.7 |

Verdicts:
- Unsloth UD-Q4_K_M: 7.1 tok/s, slower than Ora. NVFP4 experts + q8_0 attention/output are slow formats
  on Xe2 Vulkan, consistent with the per-format table. An earlier, unrecorded 13–14 tok/s report is not this file on
  this engine; still unexplained.
- output.weight q6_K → q4_K: **accepted**, +24% (77 ms vs ~96 ms per token; the predicted ~20 ms of q6_K
  LM-head time). Quality cost not measured; q6_K → q4_K on the LM head is usually small.

Next: attention q2_K/q3_K → q4_K (`mrad-attnq4k`, +122 MiB), A/B against `mrad-outq4k`.

## 2026-12-03: attention → q4_K on top of output q4_K (b12921, balanced)

`mrad-attnq4k`: same map, plus every attention weight (q, k, v, output, gate, rel, sink_proj, k/v_conv_proj)
q2_K/q3_K → q4_K. 177 tensors converted, 10.86 GB (+122 MiB). `~/models/inkling-mrad-outq4k/mrad-i1q2k-attnq4k.gguf`.

| Run | c1 decode (median) | samples | prefill ~3.3k | short TTFT |
|---|---:|---|---:|---:|
| mrad-outq4k ctl b | 12.88 | 12.66–12.95 | 129.8 | 529 ms |
| **mrad-attnq4k** | **16.86** | 16.45–17.12 | 135.8 | 443 ms |
| mrad-outq4k ctl c | 13.18 | 13.17–13.29 | 125.5 | 516 ms |

Verdict: **accepted**, +29% (59 ms vs 76 ms per token). The q2_K/q3_K dense matmul-vector kernels are slow on
Xe2 Vulkan; q4_K costs more bytes but runs far faster. Overall: Ora 8.2 → 16.9 tok/s, mradermacher as
published 10.4 → 16.9.

Sanity (temperature 0): Canberra correct; 14:35→17:10 = 2 h 35 min with correct reasoning; coherent code
reasoning; `get_weather` tool call well formed (`{"city":"Prague","unit":"c"}`). No LOOP flags in any run.

Quality caveat: attention was requantized *up* from q2_K/q3_K, so it carries no more information than
mradermacher's original; this is a speed result with i1-Q2_K-level quality (plus a q6_K → q4_K LM head).
Real quality needs attention/output quantized from a high-precision source (plan step 2–4).

## 2026-12-03: toward a recipe (no upload: quantize on first start via the launch's `prepare`)

Card `registry/cards/intel/intel-arc-140v-32gb.json` (new; unified memory). The KV floor forces ctx 131072.

Attempt 1, prepare from mradermacher i1-Q2_K (`--output-tensor-type q4_K` + attention pattern → q4_K;
the compact flags reproduce `mrad-attnq4k` byte for byte, sha256 0ef89a6b…). Lab gates (`--on endpoint`):
load, chat, reasoning, tools passed; **context failed**: at ~92k prompt tokens (85% fill) the answer ran
8,400+ tokens of thinking at ~6.7 tok/s without ending (run stopped; record in `lab/runs/`). A 32k replay
answered 58213 after 2.8k chars of "is this a hidden puzzle?" analysis. The M4 Max MLX 4-bit build answered
the same gate at 185k in one short reply. Verdict: 2-bit attention (requantized up, still 2-bit precision)
breaks long-context coherence. Rejected as a recipe.

Attempt 2, prepare from Unsloth UD-Q4_K_M @8078d149 (original NVFP4 experts in layers 0–19, q8_0 attention
and LM head) with mradermacher's i1 imatrix (@9de9256b, 392 entries): same output layout (experts q2_K /
down q4_0, attention + LM head q4_K, token_embd q2_K), 10.87 GB, ~5.5 min on CPU, deterministic (two runs
sha256 ca1f93ea…). 32k replay: 58213 after 1.2k chars of reasoning. Gates running.

Attempt 2 gates (`lab.py try --on endpoint`, server started exactly as the SDK renders it, prepare + verify run
first): **all six passed**. Decode 16.8 tok/s (gate: first 30 s of a streamed story, thinking on), prefill
80 tok/s over 91,890 prompt tokens, needle answered `58213` in 1,153 s, tool round trip with the code, 17×23 =
391 after 124 chars of thinking. Memory was tight beside a desktop session (~3–4 GB available, ~9 GB swap in
use). Recipe: `registry/recipes/intel/intel-arc-140v-32gb/inkling-2-mini.llama.cpp.128k.json`; evidence
`lab/runs/intel-arc-140v-32gb.inkling-2-mini.llama.cpp-vulkan-inkling-2-mini-q2-k-attn-q4-k-128k-arc-140v.128k.20261203T113706.json`.
`make` + `make check` pass. Pre-existing drift on main: `dist/catalog.json` is stale at HEAD, and regenerating
it drops 3 Gemma recipes from the two Spark cards in plugin/v2 (reproduced on a clean worktree of HEAD).
Omarchy Local AI detects the Arc 140V once 0xSero/omarchy-local-ai#193 lands.

## 2026-12-03: rerun on current upstream lab (new reasoning probe)

After syncing with upstream (the reasoning gate's probe changed to the train question), the same launch
(unchanged `launch_sha256` 210afa9f…) passed all six gates again: decode 15.6 tok/s, prefill 77 tok/s over
91,890 tokens, needle `58213`, reasoning 130 after 478 thinking chars, tool round trip with the code. The run
started on battery; AC was connected during the context gate, so the speed gate ran on AC while charging
(the earlier AC run measured 16.8). Run record: `data/lab-runs/…20261203T121806.json`.
