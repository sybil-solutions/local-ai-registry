# Inkling 2 Mini SQ-20 on one RX 7900 XTX — native Strata engine

Evidence for `registry/recipes/amd/rx-7900-xtx-24gb/inkling-2-mini.strata-inkling.32k.json`
(engine `strata-inkling-2-mini-sq-20-32k-4x-rx-7900-xtx@c93cd81c4cfe`, weights
`strata-engine/Inkling-2-Mini-Strata@5623ceb47d7a01db827460ce1c23e7818a75661b`) on the
existing card `registry/cards/amd/rx-7900-xtx-24gb.json`. One session on one machine
(2026-12-04, 07:40–08:20 UTC): the hill-climb measurements in `hill-climb/`, then the
`lab/lab.py try --on endpoint` run that wrote the recipe (09:20:36 local / 08:20:36 UTC).
The server the gates ran against is the engine session started at 09:19:53 local, whose log
is `run-server.log`.

## Machine

Ryzen 9 7900X (12 cores), AMD Radeon RX 7900 XTX 24 GB GDDR6 (gfx1100, 96 CUs, 20 Gbps
memory), 30 GB system RAM, Omarchy 4.5.0, kernel 7.2.15-4-omarchy, ROCm 7.2.4.
Measured copy bandwidth 784 GB/s, measured fp16 GEMM 95 TFLOPS. No other model server
running. Details in `host.json` and `meminfo.txt`; GPU inventory in `rocm-smi.txt`.

The harness's own AC detector flagged some runs ON_BATTERY (it looks for a supply of type
Mains/USB_PD that reports "online"). The flag appears between two runs with identical
numbers (93.56 and 93.59 tok/s), so it is a detection artefact, not a power event.

Host tuning used for every number below (LACT): **320 W power limit, −160 mV GPU voltage
offset, 1300 MHz VRAM**. The power cap and the VRAM clock are the machine's persistent
settings; the −160 mV offset is an LACT profile that is applied automatically while the Strata
Inkling engine runs and reverted on exit (`hill-climb/lact-config.yaml` keeps both). The gate
run used this tuned profile. Without the offset, earlier harness runs on the one-slot variant
measured 86–88 tok/s decode and 2,508–2,539 tok/s prefill at 4K.

## Engine and weights

Strata is a native (non-container) serving stack: Terminal 0.2.24 / Control 0.1.72 and the
**shape engine `strata-inkling` 0.1.73** for gfx1100, built from AMD's vision branch of the
upstream sources. The engine reads the model's own **`.strata` pack** (19.35 GB; SQ-20 build
with mixed expert codecs — SF4 on 20 layers, MX8 on 4, as the engine log reports) instead of
a GGUF or EXL3 container, so this recipe cannot use the container profiles; it is a host
launch.

The pack and its vision shard come from `strata-engine/Inkling-2-Mini-Strata` at
`5623ceb47d7a01db827460ce1c23e7818a75661b`:

| file | sha256 |
|---|---|
| `Inkling-2-Mini-SQ-20.strata` | `0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97` |
| `Inkling-2-Mini-Vision.strata` | `6589eff47f9c20bc3a032faa3d449f10bf4f04a84cc6b2ee8a44d51d2b6fc77` |

The pack embeds only the chat template, so `serve-strata-inkling.sh` exports the tokenizer
from it with `strata-inkling --export-tokenizer`. That keeps the launch reproducible without
a second Hub dependency.

## Serving shape

32,768-token context in **four slots** (the registry's 131,072-token KV floor forces
`ctx × seqs ≥ 128k` on a 24 GB card; this launch holds 135,168 KV tokens), all
**14.60 GiB of experts in VRAM** (engine log: `elastic expert pool: 3072 experts, 14.60 GiB`),
fp16 KV, the engine's `--turbo-max` tail-skip preset, draft off. Nothing is offloaded to
RAM: `rocm-smi.txt` shows 21.48 GB (20.0 GiB) of the card's 24 GB in use while serving, and
no expert spills to the RAM/SSD tier.

Drafting is deliberately off: Strata's feed carries no Inkling DFlash2 drafter, and Strata's
own launch probe is documented as reporting `mixed_gain 0.997` for speculative decoding on
this model.

## Results

`lab/lab.py try --on endpoint` wrote the recipe; all six gates pass and the evidence is in
`lab-run.json`:

| gate | result |
|---|---|
| load | `/v1/models` lists `inkling-2-mini-sq-20`; 32,768-token context |
| chat | `red, yellow, blue`, finish `stop` |
| reasoning | train problem → **130** with 277 characters of separate reasoning |
| tools | weather tool called for Paris, result quoted: code `f1466f0e` |
| context | code `58213` recalled from a 22,250-token prompt in 12.0 s |
| speed | **88.1 tok/s**, 1,325 tokens in a 15.0 s answer window (15.2 s including the request), counted by the served tokenizer |

The context gate sizes its prompt with a conservative estimate and filled **68 %** of the
window (22,250 of 32,768 tokens). A separate needle test at 28,733 tokens (88 % of the
window, needle at 50 % and 100 % depth) passed on the one-slot 32K variant; it is not part
of the gate evidence but is what the launch was qualified with.

Hill-climb numbers with the skill harness (every run reports the median of its own 3–4
single-request samples, temperature 0, no output cap). The decode, 4K prefill and concurrent
numbers below are from the four-slot launch itself; `hill-climb/benchmarks.json` names the
run and the engine session behind every number:

| | measured |
|---|---|
| decode, 1 user (four-slot launch) | **94.0 tok/s** median over three runs (93.8 / 94.0 / 94.4; best 94.4); 93.4–93.6 on the one-slot variants |
| prefill, 4K prompt (four-slot launch) | **2,694 tok/s** median (2,691 / 2,694 / 2,711) |
| prefill, 16K prompt (one-slot variant) | **2,780–2,800 tok/s** |
| prefill, 32K prompt (64K-context one-slot variant) | **2,715 tok/s** |
| TTFT, short prompt | 100 ms |
| decode, 2 concurrent streams | **136 tok/s aggregate** |
| decode, 4 concurrent streams | **191 and 195 tok/s aggregate** (best 194.7; per stream ≈ 49–52) |
| power / hotspot (harness runs) | 265–317 W, 79–84 °C |
| energy per token at 4 streams | 0.70 tok/s/W (single user: 0.35) |

The lab gate's `prefill` value (1,854 tok/s) is not a 4K benchmark: it is that gate's
22,250-token context prompt divided by the whole request's time including the answer. The
comparable 4K number on the same launch is 2,694 tok/s (median; 2,711 tok/s at best).

## What does not scale

Encode does not scale with slots: with unique concurrent prompts, the encode aggregate is
**2,259 tok/s** with one slot versus **1,967 tok/s** with four slots for four short prompts,
and for 14K-token prompts **1,442 tok/s** at two streams on the one-slot launch versus
**1,562 tok/s** at four streams on the four-slot launch (wall clock, sum of prompt tokens;
the server's per-request `prompt_ms` is not usable there). The four-slot launch is for decode
throughput and per-user fairness, not for batched prefill. Prefill remains the engine's weak
spot: about 44 % of the theoretical fp16 FLOPs ceiling and about 90 % of the practical
50 %-of-peak ceiling. An engine rebuilt from the public main branch was measured as well
(−3…−6 % prefill, +3.7 % decode) and is not used.

## Install and launch

1. Install Strata Terminal 0.2.24 (Control 0.1.72) from its signed release and select the
   engine component `0.1.73-linux-x86_64-hip-rx7900` (`strata components use 0.1.73`).
2. Put the two pinned files in `./models/Inkling-2-Mini-Strata/` and verify the sha256 sums.
3. `sh serve-strata-inkling.sh` from `registry/launches/`: it exports the tokenizer, writes
   `run-config.json`, registers the profile and starts the server on `127.0.0.1:8080`.
4. `curl http://127.0.0.1:8080/v1/models` lists `inkling-2-mini-sq-20`.

The launcher's configuration text hashes to
`ede85a5f34f48e0e98476c1581d92ce7f124bbc9d114740c460a677a29236c38`; the recipe pins the
launch by the profile pin `c93cd81c4cfe`, and the proof records the rendered-launch hash
`6d9c879a1ece13c6f85c3e2805f303080bffe40106ecbc8781b32f895afad4b6`.

## Files

| file | what |
|---|---|
| `lab-run.json` | the `lab.py try` record (recipe, proof, all gate evidence) |
| `lab-try.log` | console output of the passing gate run |
| `run-server.log` | log of the serving session the gates ran against (engine start, expert pool, KV) |
| `host.json` | machine, ROCm, engine build, host tuning |
| `meminfo.txt`, `rocm-smi.txt` | memory snapshots around the run |
| `hill-climb/benchmarks.json` | the harness measurements above, with method and exact samples |
| `hill-climb/prefill-concurrent.jsonl` | raw encode-concurrency runs |
| `hill-climb/lact-config.yaml` | the host tuning (320 W, −160 mV, 1300 MHz) |
