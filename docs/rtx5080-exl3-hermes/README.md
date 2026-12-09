# RTX 5080 EXL3 recipes + Hermes (TheBeast)

Measured on **mommy@TheBeast**, NVIDIA GeForce RTX 5080 16 GB, 2026-12-09 (Asia/Jerusalem).

These recipes are for the same models Josef asked to prove on this card:

| Registry model | Weights | Card | Ctx | Decode | Prefill | Gates |
|---|---|---|---:|---:|---:|---|
| `inkling-2-mini` | `turboderp/Inkling-2-Mini-exl3@91947fcbe5fc5a5486ca85f23979d39808a4d58f` (sc_3.60bpw) | `rtx-5080-16gb` | 131072 | 121.2 tok/s | see note | load chat reasoning tools context speed |
| `lfm3-1.7b` | `0xzknw/LFM3-1.7B-EXL3-8bpw@818e13a9f873fea88f0da29635b45dea75903ad7` (8 bpw) | `rtx-5080-16gb` | 262144 | 244.8 tok/s | 678 tok/s | load chat reasoning tools context speed |

Recipe files:

- `registry/recipes/nvidia/rtx-5080-16gb/inkling-2-mini.tabbyapi.128k.json`
- `registry/recipes/nvidia/rtx-5080-16gb/lfm3-1.7b.tabbyapi.256k.json`

Host launches (stock `tabbyapi-exl3` Docker image pins ExLlamaV3 **1.5.1**, which cannot load these weights):

- `registry/launches/tabbyapi-exl3-inkling-2-mini-sc3.6bpw-128k-rtx-5080-16gb.json`
- `registry/launches/tabbyapi-exl3-lfm3-1.7b-8bpw-256k-rtx-5080-16gb.json`

**Prefill note (Inkling):** the lab-written proof records `prefill: 38288` because the passing run reused TabbyAPI's prefix cache from a prior context gate. Cold context on the same session measured **2776** tok/s; a later cold unique-filler remasure measured **4273** tok/s. Peak VRAM for Inkling at 128k was ~15116 MiB.

## Why not Ollama / stock TabbyAPI

EXL3 is not a GGUF format. Ollama cannot load these weights. Sybil's path is TabbyAPI (or another ExLlamaV3 host) serving an OpenAI-compatible API.

The registry's digest-pinned `tabbyapi-exl3` image is ExLlamaV3 **1.5.1**. Inkling needs **≥ 1.6.8**; LFM3 needs **≥ 1.6.6**. On TheBeast we used:

- Python 3.12 venv at `~/exl3-rtx5080`
- Torch `2.10.0+cu128`
- ExLlamaV3 `1.7.1+cu128.torch2.10.0` (prebuilt wheel)
- TabbyAPI @ `a6ff172`
- Weights on `/run/media/mommy/Elements/LLMs/`

LFM3 also needed `tool_format: qwen3_coder` on this stack (the model emits Qwen-style `<tool_call>` XML; `lfm2` alone did not populate `tool_calls`).

## What had to be done to make them work with Hermes

### 1. Isolated host serve (not Docker 1.5.1)

```bash
~/exl3-rtx5080/start-lfm3.sh      # TabbyAPI :5001, LFM3, 262k, ~5 GB
~/exl3-rtx5080/start-inkling.sh   # TabbyAPI :5001, Inkling, 128k, ~15 GB
~/exl3-rtx5080/stop.sh
```

Only one model fits / is served at a time on one 16 GB card and one TabbyAPI port.

### 2. Hermes provider pointing at the OpenAI API

In `~/.hermes/config.yaml`, add a provider that talks to TabbyAPI (or a swap proxy in front of it). The **served model ids** are Tabby's directory names, not the short aliases:

```yaml
providers:
  exl3:
    name: EXL3 TabbyAPI (Inkling-2-Mini / LFM3-1.7B)
    base_url: http://127.0.0.1:5001/v1   # or :5002 if using the auto-swap proxy
    api_key: none
    discover_models: true
    models:
      LFM3-1.7B-EXL3-8bpw:
        context_length: 262144
      Inkling-2-Mini-EXL3-3.6bpw:
        context_length: 131072

model_aliases:
  lfm3-exl3:
    model: LFM3-1.7B-EXL3-8bpw
    provider: exl3
  inkling-exl3:
    model: Inkling-2-Mini-EXL3-3.6bpw
    provider: exl3
```

Then restart the gateway:

```bash
systemctl --user restart hermes-gateway.service
```

**Important:** Hermes must send the served id (`LFM3-1.7B-EXL3-8bpw` / `Inkling-2-Mini-EXL3-3.6bpw`) or an alias that maps to it. A proxy that only knows short names `lfm3-exl3` / `inkling-exl3` will not swap correctly unless those strings match what Hermes puts in `model`.

### 3. GPU visibility when Strata is on (Tabby stays on GPU when Strata is off)

On TheBeast, `~/.config/ollama/compute-mode.env` is loaded by both `ollama.service` and `hermes-local-llm` (Strata). In CPU mode it sets `OLLAMA_NUM_GPU=0` and empty `CUDA_VISIBLE_DEVICES`, which hides the GPU from **Ollama/Strata** only.

The Strata desktop toggle was wired so that:

- **ON** → switch that env to the GPU profile, restart Ollama, then start Strata.
- **OFF** → stop Strata, then switch Ollama back to CPU-only.

**TabbyAPI / EXL3 always uses the GPU**, even when that toggle is OFF. The start path forces it:

- `~/exl3-rtx5080/exl3-env.sh` exports `CUDA_VISIBLE_DEVICES=0` (override with `EXL3_CUDA_VISIBLE_DEVICES`) and does **not** source `compute-mode.env`.
- `exl3-proxy.service` sets the same env for the auto-swap proxy and its children.

You still need free VRAM (stop Strata / leave headroom before loading Inkling ~15 GB).

### 4. Optional auto-swap proxy (Hermes sees both models)

Because both models cannot stay loaded together, a small proxy on `:5002` can advertise both ids and start the matching `start-*.sh` before forwarding to TabbyAPI on `:5001`. Point Hermes `base_url` at `http://127.0.0.1:5002/v1` only after the proxy maps the **exact** model strings Hermes sends (aliases vs served names). Start scripts use `exec` and block the foreground — any swapper must launch them in the background (`Popen` / `systemd-run`) and wait for `/v1/models` on `:5001`.

## Lab evidence (local machine)

```
lab/runs/rtx-5080-16gb.lfm3-1.7b.tabbyapi-exl3-lfm3-1.7b-8bpw-256k-rtx-5080-16gb.256k.20261209T104954.json
lab/runs/rtx-5080-16gb.inkling-2-mini.tabbyapi-exl3-inkling-2-mini-sc3.6bpw-128k-rtx-5080-16gb.128k.20261209T105305.json
lab/runs/rtx-5080-16gb.inkling-2-mini.tabbyapi-exl3-inkling-2-mini-sc3.6bpw-128k-rtx-5080-16gb.128k.20261209T105426.json
```

Gates were run with:

```bash
python3 lab/lab.py try <repo>@<rev> --model <id> --engine <host-launch> \
  --card rtx-5080-16gb --on endpoint --endpoint http://127.0.0.1:5001 \
  --gpu 'NVIDIA GeForce RTX 5080 16GB (TheBeast)'
```
