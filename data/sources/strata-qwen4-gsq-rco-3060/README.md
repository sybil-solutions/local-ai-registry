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
Preparation verifies both GGUF inputs and rebuilds the trunk, native expert
pack, and bundled MTP drafter. The recipe pins the launch, and the runner
checks the prepared tensor files against the measured build.

The selected launch uses an 8,192-token prefill chunk, growing INT8 KV with
INT8 Tensor Core prompt attention (`STRATA_PROMPT_ATTN_IMMA=1`), Strata's
prefill/HC fusion flags (`STRATA_HC_Q8_FAST=1`, `STRATA_HC_Q8_BF16TC=1`,
`STRATA_PF_FUSE_COMBINE_WRITE=1`, `STRATA_PF_FUSE_INJECT=1`,
`STRATA_PF_SG_DOT=1`, `STRATA_PF_HC_REGION=1`), `--short-read 32`, a 512 MiB
VRAM reserve, and the bundled Q4 MTP drafter (`--spec 3 --spec-min-p 0.5
--mtp-q4 all`) with Strata's bundled English draft vocabulary
(`control/data/draft_vocab_en.bin`; target verification remains exact across
the full vocabulary, while draft acceptance favors English). The engine reads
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
accumulation at 50.7 TFLOPS); stock/locked RTX 3060 12 GB cards run the same
recipe cleanly, with lower prefill throughput expected and decode unaffected.
