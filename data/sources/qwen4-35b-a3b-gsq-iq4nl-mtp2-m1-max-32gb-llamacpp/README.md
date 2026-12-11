# Qwen4-35B-A3B GSQ-RCO IQ3_XXS on Apple M1 Max 32 GB: llama.cpp b13145 Metal, Unsloth IQ4_NL engram table, MTP 2, 128K

Machine: MacBook Pro (MacBookPro18,2), Apple M1 Max (32-core GPU), 32 GB unified memory, macOS 26.6.2, AC power. No sysctl changes, no sudo. One model server of mine at a time; background load is in `evidence/host.json`.

This recipe applies two changes from [Unsloth's Qwen4 guide](https://unsloth.ai/docs/models/qwen4) to the GSQ-RCO IQ3_XXS recipe of `qwen4-35b-a3b.llama.cpp.128k.gsq-iq3-xxs-mtp3.json`: MTP depth 2 instead of 3, and Unsloth's IQ4_NL engram table, loaded with `--ple` and `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, instead of the Q8_0 table.

## Pins

| Part | Pin |
|---|---|
| Engine | llama.cpp [b13145](https://github.com/ggml-org/llama.cpp/releases/tag/b13145) = `efa8709c5421c9c9303aeab8e3a30efa5534c118` (204 commits after `74e7f446`, the merge of PR #33626 "model: qwen4"). Asset `llama-b13145-bin-macos-arm64.tar.gz` sha256 `cbc6540d997a89ff2f67c4600d104011d206d85a6f2112380b82a6a902bc109f` (matches the GitHub release digest; binary reports `build 13145, commit efa8709c5`). It includes [#33778](https://github.com/ggml-org/llama.cpp/pull/33778), which fixes the MTP hidden-input norm |
| Weights | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@0742705378427bf2655f4cfbbfa4cc1a03d37a97`: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (15.54 GB, sha256 `187f5736…457d`) |
| Engram table | `unsloth/Qwen4-35B-A3B-GGUF@3260a77d6f04ad2a5b227b1915b6a1d148140fad`: `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (11.52 GB, sha256 `da740466…ba2b`) |
| Launch | `registry/launches/llama.cpp-metal-qwen4-35b-a3b-gsq-rco-iq3-xxs-iq4nl-engram-mtp2-128k-apple-m1-max-32gb.json` |

All files match the Hub LFS sha256 (`evidence/verify-*.log`, `evidence/tools/verify_lfs.py`). The benchmark also used the GSQ repo's `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (sha256 `537fac73…ba0e`) as the comparison table.

**The table fits the model.** Both table files hold one tensor, `per_layer_token_embd.weight` [128, 160003584]. The GSQ main file has the same `qwen4exp.ple.*` metadata as Unsloth's UD-IQ3_XXS (`evidence/tools/gguf_head.py`). llama.cpp accepts a PLE-only extra shard as an override, and `vmmap` showed only the IQ4_NL file mapped.

**Quality caveat:** neither IST-DASLab nor Unsloth has benchmarked IQ3_XXS weights with the IQ4_NL table. The GSQ card measured 99.6% recovery with the BF16 table. Unsloth reports mean KLD 0.0375 with IQ4_NL against 0.0352 with Q8_0 on UD-Q4_K_XL.

## Lab gates

`lab.py try --on endpoint` against the exact launch (`evidence/run-server.sh`, the launch command wrapped only in `caffeinate`): 6/6, see `evidence/lab-try.log` and `data/lab-runs/…20261210T160608.json`.

| Gate | Result |
|---|---|
| load / chat / reasoning / tools | pass (`data/lab-runs/…`) |
| context | `58213` recalled from a 106,264-token prompt (243.8 s) |
| speed | 45.7 tok/s (1,374 tokens in the first 30 s, counted with the served tokenizer) |

The v1 recipe measured 38.9 tok/s and 478 tok/s prefill on b12969; this one measures 45.7 and 436. Swap stayed at 4.19 GB during the gates; system memory peaked at 28.49 GiB, server footprint at 4.16 GiB (`evidence/memwatch-lab.jsonl`).

## Benchmark

The same prebuilt, `evidence/tools/serve.sh` and `evidence/tools/matrix.sh`, `-c 65536`, `--cache-ram 0`. "old" is the v1 launch flags; "Unsloth" adds `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`. `ctxbench`: a needle in filler text, temperature 0, thinking off, `presence_penalty` 0, 512 generated tokens, medians of 3 (64K: 1 run). Full table: `evidence/ctxbench-summary.txt`.

| Table, flags, MTP depth | Decode tok/s (short / 8K / 25K) | Prefill 8K / 25K | TTFT 8K / 25K | Acceptance | SSD reads (9 requests) |
|---|---|---|---|---|---|
| Q8_0, old, off | 49.3 / 46.8 / 45.7 | 575 / 500 | 13.1 / 45.5 s | — | 1.67 GB |
| Q8_0, old, 3 (v1 launch) | 56.4 / 51.7 / 49.9 | 496 / 452 | 15.2 / 50.3 s | 55 / 50 / 49% | 0.49 GB |
| IQ4_NL, Unsloth, off | 50.1 / 47.9 / 46.6 | 619 / 594 | 12.2 / 38.3 s | — | 1.59 GB |
| IQ4_NL, Unsloth, 1 | 59.0 / 56.5 / 55.7 | 563 / 535 | 13.4 / 42.5 s | 91 / 90 / 90% | 1.10 GB |
| **IQ4_NL, Unsloth, 2 (this recipe)** | **64.2 / 58.2 / 57.0** | 558 / 489 | 13.5 / 46.6 s | 75 / 71 / 69% | 0.77 GB |
| IQ4_NL, Unsloth, 3 | 58.7 / 54.3 / 51.0 | 532 / 464 | 14.2 / 49.0 s | 55 / 52 / 51% | 1.03 GB |
| Q8_0, Unsloth, 2 | 63.9 / 58.8 / 54.5 | 518 / 461 | 14.6 / 49.4 s | 76 / 71 / 66% | 1.81 GB |
| IQ4_NL, old, 2 | 63.5 / 51.9 / 56.5 | 501 / 448 | 15.1 / 50.8 s | 74 / 69 / 74% | 1.68 GB |

At 64K (58,024 prompt tokens): this recipe decodes 54.6 tok/s, prefill 451 tok/s, TTFT 129 s, acceptance 72%; the v1 launch on the same build decodes 42.7 tok/s. Both needles were correct.

- All requests generated 512 tokens. Two of 48 needle answers failed as refusals ("prompt injection" / "can't share that code"): one on IQ4_NL with MTP off, one on Q8_0 depth 3.
- **Memory:** model mapping 12.9–13.7 GiB resident (clean file pages, not in the footprint); server footprint 2.0 GiB without MTP and 2.3 GiB with it; system peak 26.6–27.7 GiB to 25K and 27.8–28.0 GiB at 64K; swap flat at 4.19 GB in every leg.
- **Engram reads:** 1.1–1.9 GiB of the table became resident per leg. The filler uses 20 words, so real text touches more table rows.

## Quality and tools

Six fixed prompts, thinking on, temperature 1.0, top-p 0.95, top-k 20, against the lab server: 6/6 PASS, 2,949 completion tokens, 49.9 s, all `finish=stop` (`evidence/quality.jsonl`). Tool check 3/3: Paris weather with the code repeated, `convert_currency(250, EUR, JPY)` picked from 3 tools, and no call when none was needed (`evidence/tools.jsonl`).

## Evidence

- `evidence/lab-try.log`, `evidence/server-lab.log`, `evidence/memwatch-lab.jsonl`, `evidence/run-server.sh`, `evidence/server-start.timestamp`: the lab run.
- `evidence/ctxbench-*.jsonl`, `evidence/memwatch-*.jsonl`, `evidence/rusage-*.jsonl`: one line per request with the server's `timings`, memory once per second, and server page-ins and disk reads before and after each leg.
- `evidence/tools/`: the scripts that produced them.
