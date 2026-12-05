# RTX 5070 Laptop GPU (8 GB) + Ryzen 9 8940HX: Qwen4-35B-A3B UD-Q3_K_XL + MTP + Vision (64K)

Owner-measured, **6/6 lab-verified** recipe for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-GGUF@85a51187`) on a mixed 4-tier laptop:
- **Display:** AMD Radeon 610M iGPU (owns Wayland desktop; NVIDIA GPU stays idle at ~54–146 MiB before launch)
- **Hot Accelerator:** NVIDIA GeForce RTX 5070 Laptop GPU (`8,151 MiB` GDDR7, Blackwell `sm_120`, 100 W ceiling, measured **335.6 GB/s** D2D, **42.2 TFLOPS** FP16, **28.4 GB/s** pinned PCIe 5.0 H2D)
- **Warm Compute:** AMD Ryzen 9 8940HX (16C/32T Zen 5, `AVX-512` + `BF16` + `VNNI`, 30 GiB DDR5, measured **38.4 GB/s** @ 8T)
- **Backing Store:** Local NVMe SSD (measured **56.5 kIOPS** 4 KiB `O_DIRECT`)

## Official `lab.py try --on endpoint` Result (6/6 Gates Passed)

| Metric | Value |
|---|---|
| **Gates** | `load`, `chat`, `reasoning`, `tools`, `context`, `speed` (**6/6 PASS**) |
| **Decode (30 s uncapped, tokenizer-counted)** | **59.9 tok/s** (`1,797` tokens in 30.0 s; `2,600` total in 42.7 s) |
| **Prefill (52,595-token cold unique filler)** | **574 tok/s** (91.7 s end-to-end, exact needle `58213` recalled) |
| **Vision smoke check (`mmproj-F16.gguf`)** | Passed (`Red` on generated 64×64 PNG) |
| **Peak GPU VRAM (`memwatch.sh`)** | **6,622 MiB** of 8,151 MiB |
| **Host RAM drop (`memwatch.sh`)** | **4.13 GB** (`MemAvailable` 26.09 → 21.96 GB; swap 0.00 → 0.02 GB) |

## Key Hill-Climb Findings (`PLAN.md`, `THEORY.md`, `ledger.jsonl`)
- **Mixed PCIe 5.0 + Zen 5 AVX-512 split (`--moe-cache-cpu-share 0.5`)** is the single largest lever:
  - `1.0` (100% CPU on MoE cache misses): `30.22 tok/s`
  - `0.0` (100% PCIe 5.0 H2D upload): `42.95 tok/s`
  - **`0.5` (50/50 parallel split):** **`54.55 tok/s` hill-climb median / `59.9 tok/s` lab gate**
- **Built-in MTP (`--spec-type draft-mtp --spec-draft-n-max 1`):** +10% decode over no-MTP; depth 2 (`k=2`) regressed (`36.37 tok/s`) because verifying 3 tokens triples cold routed-expert DDR5 reads.
- **8 decode threads / 10 batch threads (`-t 8 -tb 10`):** saturates 94% of Zen 5 DDR5 bandwidth (`38.4 GB/s`) while halving CPU heat vs 16 threads.
- **2,048 MiB GPU MoE cache (`--moe-cache-mib 2048`):** optimal under 8 GiB VRAM; 2,600 MiB regressed.
