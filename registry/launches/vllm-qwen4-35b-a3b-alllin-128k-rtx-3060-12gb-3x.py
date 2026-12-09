#!/usr/bin/env python3
"""Prepare and serve an all-linear W4A16/W8A16 Qwen4-35B-A3B checkpoint on 3x RTX 3060 12 GB (PP=3).

Starts from Avesed/Qwen4-35B-A3B-INT4-W4A16@884221765326a0002c6137dab4b945c0fe9fc539:
  - 10,240 routed MoE experts (AWQ INT4 g32): copied byte-identical
  - 20.5 GB FP8 PLE / Engram shards: symlinked untouched (served from pinned THP host RAM)
  - GDN linear_attn (30L), shared_expert (40L), MTP experts (256): MSE-optimal INT4 g32 (Marlin)
  - QSA self_attn (10L) & lm_head: MSE-optimal INT8 g128 (Marlin)

Then execs `vllm serve` with PP=3 (14,14,12), MTP K=3, 128K single-user context, FP8 QSA KV (1.5 GB).
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

RE_INT4_LINEAR = re.compile(
    r"^model\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))\.weight$"
)
RE_INT8_LINEAR = re.compile(
    r"^(lm_head\.weight|model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight)$"
)


def quantize_mse_sym(w_bf16, num_bits: int, group_size: int, device):
    import torch
    from compressed_tensors.compressors import pack_to_int32

    orig_shape = list(w_bf16.shape)
    rows, cols = orig_shape
    assert cols % group_size == 0, f"cols={cols} not divisible by group_size={group_size}"
    w = w_bf16.to(device=device, dtype=torch.float32)
    w_g = w.view(rows, cols // group_size, group_size)
    max_q = (1 << (num_bits - 1)) - 1
    min_q = -(1 << (num_bits - 1))
    absmax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    ratios = (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76) if num_bits == 4 else (1.00, 0.98, 0.95)
    best_scale = absmax / max_q
    best_err = torch.full((rows, cols // group_size, 1), float("inf"), device=device, dtype=torch.float32)
    for r in ratios:
        scale = (absmax * r) / max_q
        q = torch.clamp(torch.round(w_g / scale), min_q, max_q)
        err = (w_g - q * scale).pow(2).mean(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)

    q_int = torch.clamp(torch.round(w_g / best_scale), min_q, max_q).to(torch.int8).view(rows, cols)
    scale_bf16 = best_scale.squeeze(-1).to(torch.bfloat16).cpu()
    packed = pack_to_int32(q_int.cpu(), num_bits=num_bits)
    shape_t = torch.tensor(orig_shape, dtype=torch.int64)
    return packed, scale_bf16, shape_t


def prepare_checkpoint(src: Path, dst: Path) -> None:
    marker = dst / ".prepared_alllin_v1"
    if marker.exists() and (dst / "config.json").exists() and (dst / "model.safetensors.index.json").exists():
        return

    import torch
    from compressed_tensors.compressors import unpack_from_int32
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dst.mkdir(parents=True, exist_ok=True)
    src_abs = src.resolve()
    print(f"[prepare] source={src_abs} target={dst} device={device}", flush=True)

    for entry in os.listdir(src_abs):
        if entry in ("config.json", "model.safetensors.index.json") or entry.startswith("model-w4a16-"):
            continue
        dst_p = dst / entry
        if dst_p.is_symlink() or dst_p.exists():
            dst_p.unlink()
        os.symlink(src_abs / entry, dst_p)

    idx = json.loads((src_abs / "model.safetensors.index.json").read_text(encoding="utf-8"))
    new_weight_map = {k: sf for k, sf in idx["weight_map"].items() if not sf.startswith("model-w4a16-")}
    shards = sorted({sf for sf in idx["weight_map"].values() if sf.startswith("model-w4a16-")})

    with torch.no_grad():
        for sf in shards:
            ts = time.monotonic()
            out_tensors = {}
            with safe_open(str(src_abs / sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    t = f.get_tensor(k)
                    if RE_INT4_LINEAR.match(k):
                        base = k[: -len(".weight")]
                        wp, ws, wsh = quantize_mse_sym(t, 4, 32, device)
                        out_tensors[f"{base}.weight_packed"] = wp
                        out_tensors[f"{base}.weight_scale"] = ws
                        out_tensors[f"{base}.weight_shape"] = wsh
                    elif RE_INT8_LINEAR.match(k):
                        base = k[: -len(".weight")]
                        wp, ws, wsh = quantize_mse_sym(t, 8, 128, device)
                        out_tensors[f"{base}.weight_packed"] = wp
                        out_tensors[f"{base}.weight_scale"] = ws
                        out_tensors[f"{base}.weight_shape"] = wsh
                    elif k == "mtp.layers.0.mlp.experts.gate_up_proj":
                        half = t.shape[1] // 2
                        for e in range(t.shape[0]):
                            for pname, sub in (("gate_proj", t[e, :half, :]), ("up_proj", t[e, half:, :])):
                                base = f"mtp.layers.0.mlp.experts.{e}.{pname}"
                                wp, ws, wsh = quantize_mse_sym(sub, 4, 32, device)
                                out_tensors[f"{base}.weight_packed"] = wp
                                out_tensors[f"{base}.weight_scale"] = ws
                                out_tensors[f"{base}.weight_shape"] = wsh
                    elif k == "mtp.layers.0.mlp.experts.down_proj":
                        for e in range(t.shape[0]):
                            base = f"mtp.layers.0.mlp.experts.{e}.down_proj"
                            wp, ws, wsh = quantize_mse_sym(t[e], 4, 32, device)
                            out_tensors[f"{base}.weight_packed"] = wp
                            out_tensors[f"{base}.weight_scale"] = ws
                            out_tensors[f"{base}.weight_shape"] = wsh
                    else:
                        out_tensors[k] = t

            dst_sf = dst / sf
            save_file(out_tensors, str(dst_sf))
            for nk in out_tensors:
                new_weight_map[nk] = sf
            print(f"[prepare] wrote {sf} ({dst_sf.stat().st_size / 1e9:.2f} GB, {time.monotonic() - ts:.1f}s)", flush=True)

    with safe_open(str(dst / "model-w4a16-00001.safetensors"), framework="pt") as f:
        u4 = unpack_from_int32(
            f.get_tensor("model.language_model.layers.0.linear_attn.out_proj.weight_packed"),
            4,
            torch.Size(f.get_tensor("model.language_model.layers.0.linear_attn.out_proj.weight_shape").tolist()),
        )
        assert u4.shape == torch.Size([2048, 4096]) and u4.min() >= -8 and u4.max() <= 7
    with safe_open(str(dst / "model-w4a16-00005.safetensors"), framework="pt") as f:
        u8 = unpack_from_int32(
            f.get_tensor("lm_head.weight_packed"),
            8,
            torch.Size(f.get_tensor("lm_head.weight_shape").tolist()),
        )
        assert u8.shape == torch.Size([248320, 2048]) and u8.min() >= -128 and u8.max() <= 127

    total_bytes = sum((dst / sf).stat().st_size for sf in set(new_weight_map.values()))
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    cfg = json.loads((src_abs / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "kv_cache_scheme": None,
        "config_groups": {
            "group_int8": {
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "targets": [
                    "lm_head",
                    "re:.*lm_head$",
                    "re:.*self_attn[.](qkv_proj|q_proj|k_proj|v_proj|o_proj)$",
                ],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": 128,
                    "num_bits": 8,
                    "observer": "mse",
                    "observer_kwargs": {},
                    "strategy": "group",
                    "symmetric": True,
                    "type": "int",
                },
            },
            "group_int4": {
                "format": "pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": 32,
                    "num_bits": 4,
                    "observer": "mse",
                    "observer_kwargs": {},
                    "strategy": "group",
                    "symmetric": True,
                    "type": "int",
                },
            },
        },
        "ignore": [
            "re:.*embed_tokens$",
            "re:.*visual.*",
            "re:.*linear_attn[.](conv1d|in_proj_ba|in_proj_a|in_proj_b)$",
            "re:.*self_attn[.]indexer.*",
            "re:.*mlp[.]gate$",
            "re:.*shared_expert_gate$",
            "re:.*hyper_connection.*",
            "re:.*[.]ple[.].*",
            "re:.*mtp[.](fc_embedding|fc_hidden|hyper_connection.*|layers[.][0-9]+[.](attn_hyper_connection|mlp_hyper_connection|self_attn|linear_attn|mlp[.]gate|mlp[.]shared_expert).*)",
        ],
    }
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[prepare] done in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", default="qwen4-35b-a3b")
    args = ap.parse_args()

    prepare_checkpoint(Path(args.src), Path(args.dst))

    cmd = [
        "vllm",
        "serve",
        str(Path(args.dst).resolve()),
        "--served-model-name",
        args.served_model_name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--pipeline-parallel-size",
        "3",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8",
        "--language-model-only",
        "--max-model-len",
        "131072",
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        "1024",
        "--gpu-memory-utilization",
        "0.90",
        "--kv-cache-memory-bytes",
        "1500000000",
        "--engram-config",
        '{"cpu_offload": true, "use_thp": true}',
        "--compilation-config",
        '{"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4]}',
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--reasoning-parser",
        "qwen4",
        "--trust-remote-code",
    ]
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
