# Qwen4-35B-A3B GSQ-RCO on the RTX 3060

This is a native Linux x86-64 Strata launch for one RTX 3060 with 12 GB VRAM
and a CUDA 13-compatible NVIDIA driver. It serves text on loopback with a
262,144-token window and one active sequence. Concurrent clients queue.

## Reproduce the launch

Run from the Local AI Registry checkout containing this recipe. The runner
keeps everything in `strata-qwen4-3060/` under that checkout. Put the directory
on local NVMe storage, using a symlink if the repository sits on another drive.
The launcher requires Bash, curl, tar, sha256sum and the Hugging Face CLI for
the steps below. Strata's pinned control archive provides Python and the runtime
dependencies.

```bash
runner=data/sources/strata-qwen4-gsq-rco-3060/run.sh
bash "$runner" --install
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
  --revision 57c1c9fe6aeb68330d48cbe970f17e514896ba88 \
  --local-dir strata-qwen4-3060/weights
bash "$runner" --prepare
STRATA_NO_ACQUIRE=1 GGML_NO_BACKTRACE=1 bash "$runner"
```

The installer verifies the v0.2.29 release archives for Strata control 0.1.77
and q4-lite 0.1.77 CUDA 13, the control commit, and the engine executable.
Preparation verifies both pinned GGUF inputs and, when building a fresh
`strata-qwen4-3060/prepared/` directory, verifies the eight generated tensor
and profile files before moving the staged directory into place atomically.
Cached `prepared/` directories, `prepared/pack/tokenizer/`, and
`control/data/draft_vocab_en.bin` (digest `36915152...` recorded in
`measured.json`) are not re-verified on reuse by this proven runner; because
modifying `run.sh` changes its SHA-256 in `install` and therefore invalidates
the host `@pin` under `lab/lab.py`, runner hardening is deferred to a follow-up
PR with a fresh clean-directory GPU `lab/lab.py try` run. At pinned commit
`57c1c9fe6aeb68330d48cbe970f17e514896ba88`,
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` contains only
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (there is no
`00002-of-00002.gguf` shard in the repository; the separate `ngram/` GGUF is
the second weight component). Note that a fresh clean-directory
`--install -> --prepare -> serve` run has not been re-executed.

The selected launch uses an 8,192-token prefill chunk, growing INT8 KV with
INT8 Tensor Core prompt attention (`STRATA_PROMPT_ATTN_IMMA=1`), Strata's
prefill/HC fusion flags (`STRATA_HC_Q8_FAST=1`, `STRATA_HC_Q8_BF16TC=1`,
`STRATA_PF_FUSE_COMBINE_WRITE=1`, `STRATA_PF_FUSE_INJECT=1`,
`STRATA_PF_SG_DOT=1`, `STRATA_PF_HC_REGION=1`), `--short-read 32`, a 512 MiB
VRAM reserve, and the bundled Q4 MTP drafter (`--spec 3 --spec-min-p 0.5
--mtp-q4 all`) with Strata's bundled English draft vocabulary
(`control/data/draft_vocab_en.bin`; target verification remains exact across
the full vocabulary, while draft acceptance favors English). `STRATA_ROUTE_TAIL_SKIP=0`
reported in `measured.json`'s `effective_engine_environment` reflects Strata's
engine default (not explicitly overridden in `serve.template.json`). The engine reads
the Q8_0 n-gram table from NVMe. The default reasoning effort is high. The
explicit `answer_room: false` disables Strata's automatic reasoning budget.
Generation still fits within the tokens remaining in the context window.

The generated engine argv, measured resource use, baseline comparison and
registry gate results accompany the recipe. Gate and comparison requests omit
output length limits. Gate speed uses the serving tokenizer and follows the
registry's sampling and timing protocol. The uncapped comparison uses greedy
decoding with reasoning off and the same checkpoint in both configurations.
Owner measurements were captured with `gpu_unlock` 2.0.0 active
(`gpu_unlock.targets=all`, unlocking full-rate FP16/BF16->FP32 Tensor Core
accumulation at 50.7 TFLOPS); stock/locked RTX 3060 12 GB throughput was not
measured — lower prefill throughput is expected on stock cards, and decode
parity is expected rather than demonstrated (MTP multi-token verification may
also exercise Tensor Core paths).

The launch JSON's `setup` text matches the `2026-12-10` lab proofs verbatim,
so both the host engine pin (`@5e19f3a80ae1`) and rendered `launch_sha256`
(`0096cc1a276dddf0db3f72e105e6e6d321cdc4b009a8f033f1db84903611806f`) match
both recorded proof logs and `measured.json` bit-for-bit.
