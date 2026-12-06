# Qwen4-35B-A3B GSQ-RCO IQ3_XXS on Apple M1 Max 32 GB: llama.cpp b12969 Metal, Q8_0 n-gram table, MTP 3, 128K

Machine: MacBook Pro (MacBookPro18,2), Apple M1 Max (32-core GPU), 32 GB unified memory, macOS 26.6.2, AC power. No sysctl changes, no sudo. One model server of mine at a time; background load is in `evidence/host.json`.

## Pins

| Part | Pin |
|---|---|
| Engine | llama.cpp [b12969](https://github.com/ggml-org/llama.cpp/releases/tag/b12969) = `74e7f44650e264c311e777cd894e24f9847dc050`, the merge of [PR #33626 "model: qwen4"](https://github.com/ggml-org/llama.cpp/pull/33626). Asset `llama-b12969-bin-macos-arm64.tar.gz` sha256 `e0cc727cd259ab9d6019c42fac923bada1ea6b99399922ee80b0ade3f4ed61f9` (matches the GitHub release digest; binary reports `build 12969, commit 74e7f4465`) |
| Weights | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@0742705378427bf2655f4cfbbfa4cc1a03d37a97`: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (15.54 GB, sha256 `187f5736…457d`) and `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB, sha256 `537fac73…ba0e`), both checked against the Hub LFS sha256 (`evidence/tools/verify_lfs.py`) |
| Launch | `registry/launches/llama.cpp-metal-qwen4-35b-a3b-gsq-rco-iq3-xxs-mtp3-128k-apple-m1-max-32gb.json` |

The model card measured quality (99.6% of the BF16 task average for IQ3_XXS) with the **BF16** n-gram table (40.96 GB). This recipe uses the **Q8_0** table, which the card has not benchmarked.

## Lab gates

`lab.py try --on endpoint` against the exact launch (`evidence/run-server.sh`, the launch command wrapped only in `caffeinate`): 6/6, see `evidence/lab-try.log` and `data/lab-runs/…20261206T161156.json`.

| Gate | Result |
|---|---|
| load / chat | `qwen4-35b-a3b` listed; `Red, yellow, blue`, finish `stop` |
| reasoning | thinking returned separately; answer `130` |
| tools | `get_weather(city="Paris")`; the reply quotes the tool's random code `04354406` |
| context | `58213` recalled from a 106,264-token prompt (222.3 s) |
| speed | 38.9 tok/s (1,167 tokens in the first 30 s, counted with the served tokenizer) |

The speed gate's story (temperature 0.8, thinking on) accepted 28.5% of MTP drafts (server log). System memory peaked at 27.28 GiB during the gates, from 11.21 GiB before the start; swap did not grow (`evidence/memwatch-lab.jsonl`).

## Benchmark

Built from source at the same commit (`-DGGML_METAL=ON`, Release), `evidence/tools/serve.sh`: the same model, table and `--cache-ram 0`, with and without MTP 3, at `-c 65536` (and `-c 262144` for 128K/256K). `ctxbench`: a needle in filler text, temperature 0, thinking off, `presence_penalty` 0, 512 generated tokens, medians of 3 (64K MTP, 128K and 256K: 1 run). Every needle answer was correct. Full table: `evidence/ctxbench-summary.txt`.

| Setup | Decode tok/s (short / 8K / 25K / 64K) | Prefill tok/s (8K / 25K / 64K) | TTFT 8K / 25K | MTP acceptance |
|---|---|---|---|---|
| **MTP 3 (this recipe)** | **55.4 / 51.1 / 48.8 / 46.6** | 554 / 513 / 488 | 13.6 / 44.4 s | 52% / 50% / 48% / 49% |
| no MTP | 47.6 / 45.7 / 44.2 / 41.4 | 621 / 595 / 569 | 12.1 / 38.2 s | — |

Without MTP: 37.3 tok/s decode and 541 tok/s prefill at 116K tokens; 32.0 tok/s and 461 tok/s at 232K tokens (TTFT 503 s).

- **Memory:** llama.cpp wraps the memory-mapped model file in Metal buffers, so the weights (13.1–13.9 GiB resident) do not count in the process footprint. The server footprint was 2.0–2.3 GiB at `-c 65536`, 3.7–4.2 GiB at this launch's 131,072, 6.7–6.9 GiB at 262,144. System memory peaked at 25.6 GiB to 25K (27.1 GiB with MTP) and 29.5 GiB at 128K and 256K. Swap stayed flat to 64K, then grew 0.3 GB at 128K and 0.7 GB at 256K.
- **n-gram table reads:** only 0.8–1.9 GiB of the 20.3 GiB mapping became resident. The server read 1.67 GB from the SSD for the nine no-MTP requests to 25K and 8.06 GB at 256K, where memory pressure dropped mapped pages and read them again (`evidence/rusage-*.jsonl`, from `proc_pid_rusage` and `vmmap`). The filler uses 20 words, so real text touches more table rows.

## Quality and tools

Six fixed prompts (intervals, bug fix, SQL, counting, scheduling, trace), thinking on, temperature 1.0, top-p 0.95, top-k 20, MTP on: 6/6 PASS, 2,620 completion tokens, all `finish=stop` (`evidence/quality.jsonl`). Tool check 3/3: Paris weather with the code repeated, `convert_currency(250, EUR, JPY)` picked from 3 tools, and "Tokyo" with no call (`evidence/tools.jsonl`).

## Evidence

- `evidence/lab-try.log`, `evidence/server-lab.log`, `evidence/memwatch-lab.jsonl`, `evidence/run-server.sh`, `evidence/server-start.timestamp`: the lab run.
- `evidence/ctxbench-*.jsonl`, `evidence/memwatch-*.jsonl`, `evidence/rusage-*.jsonl`: one line per request with the server's `timings`, memory once per second, and server page-ins and disk reads before and after each leg.
- `evidence/tools/`: the scripts that produced them.
