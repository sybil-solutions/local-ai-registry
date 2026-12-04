# Qwen4-35B-A3B on Intel Arc 140V: llama.cpp Vulkan

Machine: Core Ultra 7 258V, Arc 140V iGPU (Xe2), 32 GB LPDDR5X-8533 shared, ~136 GB/s. AC power, `balanced`
profile (not changed). Engine: `ghcr.io/ggml-org/llama.cpp@sha256:625192ea…` (server-vulkan, b12973, `59b716523`).
Weights: `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937d87d799be9a10fa30732ee31432c`.

## Targets

- Decode ≥ 17 tok/s, 20+ preferred (c1, median of 6 over `bench.py`'s fixed prompts, thinking off).
- Memory: as little pinned as possible. GPU buffers on this iGPU are pinned system RAM (`GPUActive` in
  `/proc/meminfo`); page-cache-backed mmap is fine because the kernel can take it back.
- The desktop must stay usable: `guard.sh` stops the server when MemAvailable + GPUReclaim < 4 GiB, or memory PSI
  full avg10 > 5% while below 8 GiB.

## Model facts (from the GGUF)

40 layers in 10 blocks of 3 Gated DeltaNet + 1 sparse-attention layer, plus one MTP layer (`blk.40`). Hidden 2048,
4 hyper-connection streams. 256 experts, 8 used, expert FFN 512 (K-quants fit every expert tensor), shared expert
512. Attention: 16 heads, 2 KV heads, head dim 256; indexer 4 heads × 128, top-k 2048. KV is tiny: 160 MiB at 32k
f16 (+40 MiB indexer). n-gram table `per_layer_token_embd` 160M rows × 128 (20.5B params), IQ4_NL, 11.5 GB, its own
split (identical file across UD-IQ1_S … UD-Q4_K_XL, sha256 `419b9385…`).

All new ops have Vulkan kernels (fused hyper-connection pre/comb/post, lightning indexer, top-k mask,
gated_delta_net d128): 5,390 graph nodes, 2 splits (the n-gram lookup on the CPU). No kernel work needed.

## Log

### 2026-12-04, smoke test (UD-IQ1_S, `llama completion` / `llama bench`)

pp4096 306 tok/s, tg128 25.3; at 16k depth pp 173, tg 21.7. Without `--load-mode mmap` the table was loaded
into anonymous RAM: 8.5 GB GPU + 11 GB table + buffers ≈ 20 GB, which pushed the desktop into swap and broke
the display stack until a reboot. Always `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`.

### 2026-12-04, UD-IQ1_S, everything on the GPU, table lazily mmapped (`iq1-gpu`, `iq1-gpu-b`)

c1 22.0 / 22.7 tok/s, prefill ~4k 222 / 271 tok/s, startup 12 s, pinned peak 10.1 GiB. The table stays in page
cache (reclaimable). **Accepted** as the baseline.

### 2026-12-04, experts in host memory with a GPU expert cache (`--cpu-moe --moe-cache-mib N`)

| cache | share of experts (~7.3 GB) | c1 tok/s | pinned peak |
|---|---|---|---|
| none (all on GPU) | 100% | 22.0–22.7 | 10.1 GiB |
| 5400 MiB | ~74% | 16.3 | 8.5 GiB |
| 3600 MiB | ~49% | 15.0 | 6.7 GiB |
| 1800 MiB | ~25% | 13.4 | 5.0 GiB |

**Rejected** for the speed target. The curve is flat (13.4 → 16.3 from 25% to 74% cached), so the cost is
mostly fixed per MoE layer (a host round trip to resolve the cache, ~16 ms/token at 74%), not misses. It is the
right tool for a low-memory profile (5 GiB pinned at 13 tok/s), not for 17–20. Higher-precision experts would
make it worse: the same cache size holds fewer of them.

### 2026-12-04, MTP speculative decoding (`--spec-type draft-mtp`, MTP layer from the same file)

| draft n-max | c1 tok/s | controls |
|---|---|---|
| 1 | 25.2, 25.2 | 21.3 / 22.3 around the second run |
| 2 | 24.3, 23.7 | 22.0 / 22.7 |
| 3 | 18.6 | |

**Accepted: n-max 1** (+13–18%), pinned +0.7 GiB. Acceptance 41–73% at n-max 2, best on code. Longer drafts
lose: verifying more tokens touches more experts. (The first n-max 1 / 3 attempts were stopped by an over-eager
guard, a PSI spike while I hashed an 11 GB file with plenty of memory free; the guard now needs low headroom too.)

### Unsloth's larger quants don't fit the hardware

Read from the GGUF headers: UD-Q2_K_XL / UD-Q3_K_XL use IQ3_XXS / IQ3_S / IQ4_XS experts, q8_0 attention and a
q6_K LM head: the slow kernels on Xe2 (see the Inkling log: q8_0 ~34 GB/s, q6_K ~17, iq formats 15–20, q4_K 75–110,
q2_K experts ~35). Same conclusion as Inkling: requantize for the hardware.

### 2026-12-04, own requant `q2k` (`quantize.sh`)

From UD-Q4_K_XL (split 1, `c70ce391…`) with Unsloth's imatrix: experts q2_K (MTP layer q4_K), attention,
`attn_qkv_gate`, `ssm_out`, shared experts, hyper-connection projections, LM head and token embedding q4_K;
indexer and PLE projections bf16, `ssm_beta_alpha` / `output_hc_*` q8_0, n-gram table copied byte-identical.
12 min on 6 CPU threads; main split 12.8 GB.

Quality proxy: perplexity on `ppl-corpus.txt` (repo README + docs, two Python files, a launch JSON; 29 × 512
tokens), everything on the GPU (`ppl.sh`).

| | c1 tok/s | + MTP n-max 1 | prefill ~2.8k | pinned peak | PPL |
|---|---|---|---|---|---|
| UD-IQ1_S as published | 21.3–22.7 | 25.2 | 222–271 | 10.1 / 10.9 GiB | **6.50 ± 0.19** |
| `q2k` | 25.7 / 25.9 | **28.6** | 267–281 | 13.2 / 13.9 GiB | 6.76 ± 0.21 |

Verdict: **rejected for now.** q2_K experts are faster as predicted (35 GB/s kernels vs ~15 for IQ1/IQ2), but
worse on perplexity than Unsloth's imatrix IQ1_S/IQ1_M/IQ2_XXS mix *and* 2.4–3 GiB more pinned. Both are
already above the speed target, so speed is not what to buy. Untested suspects for the quality loss: the dense
layers dropped from q5_K/q8_0 to q4_K (notably the hyper-connection projections, q8_0 in every Unsloth quant),
and requantizing q4_K/q5_K/q6_K experts instead of quantizing from BF16.

Loading pins ~12 GiB in a few seconds, so the kernel evicts page cache in a burst: memory PSI full avg10 peaks
at 10–19% for ~15 s at startup with ≥12 GiB headroom, then returns to 0. Expect a brief desktop stutter on
server start, nothing during serving.

### 2026-12-04, UD-IQ2_XXS as published (`iq2-*`)

Main split 11.9 GB (`514843cf…`), same n-gram split. Experts IQ2_XXS/IQ2_XS-class, dense layers as in IQ1_S.

| | c1 tok/s | + MTP n-max 1 | pinned peak | PPL |
|---|---|---|---|---|
| UD-IQ1_S | 21.3–22.7 | 25.2 | 10.1 / 10.9 GiB | 6.50 ± 0.19 |
| **UD-IQ2_XXS** | 19.3 / 19.5 | **21.9** | 12.1 / 12.8 GiB | **6.24 ± 0.18** |
| `q2k` (own) | 25.7 / 25.9 | 28.6 | 13.2 / 13.9 GiB | 6.76 ± 0.21 |

**Accepted** as the recipe's weights: the best perplexity of the three for ~2 GiB more pinned than IQ1_S, and
still above the 17–20 tok/s target with MTP.

### 2026-12-04, 128k window (the registry's KV floor: setups over 8 GB must hold 131,072 tokens)

| UD-IQ2_XXS + MTP 1, `-c 131072` | c1 tok/s | prefill ~2.8k | pinned peak | lowest headroom |
|---|---|---|---|---|
| f16 KV | 22.4 | 221 | 16.6 GiB | 7.3 GB |
| **q8_0 KV** | 20.9 | 183 | **14.8 GiB** | 8.9 GB |

**Accepted: q8_0 KV**, 1.9 GiB less pinned for −7% decode; pinned memory is the constraint here, speed is not.

### 2026-12-04, lab gates on UD-IQ2_XXS at 128k: too tight beside a desktop

Two attempts, both stopped by `guard.sh` during the context gate (~111k-token prompt, prefill ~84 tok/s average
at 50%): load, chat, reasoning and tools passed. The model held flat at 14.6 GiB pinned; the desktop grew from
~4 to ~7 GB anonymous memory (browser) during the 15-minute prefill, headroom fell to 7.8 and then 4.4 GB, and
page-cache refaults (n-gram rows, file cache squeezed to ~4 GB) pushed memory PSI full to 7–8%. Verdict:
**rejected** for this card in daily use. Switched to UD-IQ1_S (owner's call): 2.1 GiB less pinned.

| `-c 131072`, q8_0 KV, MTP 1 | c1 tok/s | prefill ~2.8k | pinned peak | lowest headroom |
|---|---|---|---|---|
| UD-IQ2_XXS | 20.9 | 183 | 14.8 GiB | 8.9 GB |
| **UD-IQ1_S** | **23.6** | 215 | **12.5 GiB** | 9.5 GB |

### 2026-12-04, lab gates on UD-IQ1_S at 128k (`gates.sh`): all six passed

Server started exactly as `lab.py render` gives it, weights laid out as the SDK downloads them
(`~/models/Qwen4-35B-A3B-GGUF-85a51187/UD-IQ1_S/`), on AC, `balanced`, beside the owner's desktop session.

- load, chat ("Red, yellow, blue"), reasoning (130 after 140 thinking chars), tools (`get_weather` Paris, the
  code `948ec6c9` used in the reply, no repeat call).
- context: needle `58213` found in a 106,264-token prompt; 1,728 s for the request (prefill 61 tok/s overall,
  ~175 tok/s in the first 10%, falling with depth).
- speed: 22.5 tok/s over the first 30 s of the story (thinking on, MTP drafts not counted as accepted).
- Memory over the run: GPU (`GPUActive`) peak 14.2 GiB system-wide (~12.7 GiB the server), lowest headroom
  8.3 GB, PSI full 19% only in the load burst at startup.

Evidence: `lab/runs/intel-arc-140v-32gb.qwen4-35b-a3b.llama.cpp-vulkan-qwen4-35b-a3b-ud-iq1-s-mtp-128k-arc-140v.128k.20261204T143909.json`.
Recipe: `registry/recipes/intel/intel-arc-140v-32gb/qwen4-35b-a3b.llama.cpp.128k.json`, now the card's first
pick. `make` and `make check` pass; the regenerated catalog and plugin files differ from HEAD only by this recipe.

## STATUS

Done: UD-IQ1_S as published + MTP n-max 1 + q8_0 KV at 128k, n-gram table lazily mmapped from disk
(`registry/launches/llama.cpp-vulkan-qwen4-35b-a3b-ud-iq1-s-mtp-128k-arc-140v.json`), 22.5–23.6 tok/s,
~12.5 GiB pinned.

Not done: a `needs` block for the launch (`disk_gb` 21.3; the table is read from disk while serving). Adding it
changes the launch hash the proof is bound to, so it needs a gate rerun. Quality is measured only by the gates
and perplexity on a ~15k-token corpus.

Remaining levers, not pursued: requant diagnostics (dense layers kept at source precision, quantizing from BF16),
UD-IQ2_XS/IQ2_S for more quality at more pinned memory, `--cpu-moe` + expert cache as a separate low-memory
recipe (~5–7 GiB pinned at 13–15 tok/s).
