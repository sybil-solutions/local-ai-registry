#!/usr/bin/env python3
"""Modular benchmark and verification harness for Qwen4-35B-A3B on RX 9070 XT (RDNA4).

Drives TabbyAPI via serve/run_tabby_qwen4.sh (or direct fallback when the launcher or
tabbyAPI/config.yml is absent) against EXL3_TREE=wt-ba401909 and TABBY_TREE=tabby-qwen4
on an isolated local port (default 18082; refuses 8096 unless --allow-port-8096).

Phases (--phase):
  core       Single (6x seq) & concurrent (2/3/4 slots) greedy coding (temp=0, 1000 tok)
             + sampled prose (temp=0.7/0.8), VRAM/RAM/RSS/draft-accept/OOM telemetry.
  tuning-ab  EXL3_TUNING=0 vs EXL3_TUNING=1 A/B (single code, 4x conc, 32k prefill+decode)
             with greedy token-identity verification.
  longctx    Diverse non-repetitive long-context prefill/decode + exact needle recall at
             32k, 128k, 240k+ tokens, plus concurrent multi-needle (2x100k, 3x70k).
  matrix     Desktop-sharing VRAM/RAM matrix across SPLIT=96/128/160 x ballast 0/1000/1900
             MiB at --draft (default dflash2), + optional DRAFT=mtp, DRAFT=none and
             NGRAM_RAM=1 ablations.
  features   Vision (generated 640x360 & 1920x1080 PNG test cards), qwen3_coder tool
             calling (non-streamed + streamed SSE + multi-turn), and all 8
             qwen4-effort-aliases (off/none/low/minimal/medium/high/xhigh/max).
  all        Run all five phases in sequence.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import glob
import io
import json
import math
import os
import random
import re
import secrets
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

ROOT = Path(os.environ.get("EXL3_BENCH_ROOT", "~/Projects/exl3-rdna4")).expanduser()
DEFAULT_EXL3_TREE = ROOT / "wt-ba401909"
DEFAULT_TABBY_TREE = ROOT / "tabby-qwen4"
DEFAULT_LAUNCHER = ROOT / "recipe-qwen4" / "serve" / "run_tabby_qwen4.sh"
DEFAULT_MODELS_DIR = ROOT / "models"
DEFAULT_MODEL_NAME = "Qwen4-35B-A3B-EXL3-3.65bpw"
# RadixArk/Qwen4-35B-A3B-Dflash2 @ cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7, BF16 as published (next to the main model)
DEFAULT_DRAFT_NAME = "Qwen4-35B-A3B-DFlash2-bf16"
DRAFT_MODES = ("dflash2", "mtp", "none")
DEFAULT_VENV = ROOT / "exllamav3-rocm" / ".venv-rocm"
DEFAULT_DEPS_DIR = ROOT / "deps"
DEFAULT_OUT_DIR = ROOT / "qwen4" / "results"
DEFAULT_BASE_CONFIG_CANDIDATES = (
    ROOT / "recipe-qwen4" / "serve" / "config.qwen4.yml",
    ROOT / "qwen4" / "config-256k-q4-split96.yml",
)

TOPICS = [
    "an LRU cache class",
    "a token-bucket rate limiter",
    "a trie with prefix search",
    "a min-heap priority queue",
    "an interval tree",
    "a ring buffer",
]

PROSE_PROMPTS = [
    (
        "prose_essay_t07",
        "Write a detailed, engaging essay about the history of the printing press and its effect on European society.",
        {"temperature": 0.7, "top_p": 0.95, "top_k": 20},
        800,
    ),
    (
        "prose_story_t08",
        "Write a detailed 600-word story about a lighthouse keeper during an autumn storm.",
        {"temperature": 0.8, "top_p": 0.95, "top_k": 20},
        800,
    ),
]

EFFORT_ALIASES = [
    ("off", "off", False),
    ("none", "off", False),
    ("low", "low", True),
    ("minimal", "low", True),
    ("medium", "high", True),
    ("high", "high", True),
    ("xhigh", "xhigh", True),
    ("max", "xhigh", True),
]

VISION_COLOURS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink",
    "black", "white", "grey", "gray", "brown",
}
VISION_SHAPES = {"circle": "circle", "square": "square", "rectangle": "square"}

# ---------------------------------------------------------------------------
# Internal VRAM ballast mode (launched as a subprocess by --phase matrix)
# ---------------------------------------------------------------------------


def run_ballast_worker(mib: int) -> None:
    """Hold `mib` MiB of VRAM on GPU 0 until SIGTERM/SIGINT."""
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    import torch

    def _stop(_sig, _frame):
        sys.exit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    _buf = torch.ones(mib * 1024 * 1024, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    print(f"BALLAST_READY {mib}", flush=True)
    while True:
        time.sleep(60)


# ---------------------------------------------------------------------------
# Hardware & process telemetry (sysfs VRAM, amdgpu fdinfo, /proc/meminfo, RSS)
# ---------------------------------------------------------------------------


def find_discrete_gpu_sysfs() -> tuple[str | None, str | None]:
    """Return (mem_info_vram_used_path, mem_info_vram_total_path) for the discrete AMD GPU."""
    # Prefer RX 9070 XT PCI device ID 0x7550, fallback to largest VRAM total.
    candidates: list[tuple[bool, int, str, str]] = []
    for dev_dir in sorted(glob.glob("/sys/class/drm/card[0-9]/device")):
        used_p = os.path.join(dev_dir, "mem_info_vram_used")
        tot_p = os.path.join(dev_dir, "mem_info_vram_total")
        if not (os.path.isfile(used_p) and os.path.isfile(tot_p)):
            continue
        try:
            tot = int(Path(tot_p).read_text().strip())
        except Exception:
            tot = 0
        dev_id = ""
        dev_file = os.path.join(dev_dir, "device")
        try:
            dev_id = Path(dev_file).read_text().strip().lower()
        except Exception:
            pass
        candidates.append((dev_id == "0x7550", tot, used_p, tot_p))
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2], candidates[0][3]


def read_vram_mib(used_path: str | None) -> float:
    if not used_path:
        return 0.0
    try:
        return int(Path(used_path).read_text().strip()) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def read_mem_available_mib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _descendant_pids(root_pid: int) -> list[int]:
    """Return [root_pid] plus any live descendant PIDs."""
    pids = [root_pid]
    seen = {root_pid}
    queue = [root_pid]
    while queue:
        cur = queue.pop(0)
        try:
            children_path = f"/proc/{cur}/task/{cur}/children"
            if os.path.isfile(children_path):
                for tok in Path(children_path).read_text().split():
                    cpid = int(tok)
                    if cpid not in seen:
                        seen.add(cpid)
                        pids.append(cpid)
                        queue.append(cpid)
        except Exception:
            pass
    return pids


def read_proc_rss_mib(pid: int) -> float:
    total_kib = 0
    for p in _descendant_pids(pid):
        try:
            with open(f"/proc/{p}/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total_kib += int(line.split()[1])
                        break
        except Exception:
            pass
    return total_kib / 1024.0


def read_proc_vram_fdinfo_mib(pid: int) -> float:
    """Sum amdgpu drm-memory-vram across unique drm-client-ids for pid and descendants."""
    clients: dict[str, int] = {}
    for p in _descendant_pids(pid):
        fdinfo_dir = f"/proc/{p}/fdinfo"
        try:
            entries = os.listdir(fdinfo_dir)
        except Exception:
            continue
        for entry in entries:
            try:
                text = Path(fdinfo_dir, entry).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            cid = None
            vram_kib = None
            for line in text.splitlines():
                if line.startswith("drm-client-id:"):
                    cid = line.split(":", 1)[1].strip()
                elif line.startswith("drm-memory-vram:"):
                    parts = line.split(":", 1)[1].strip().split()
                    if parts:
                        val = int(parts[0])
                        unit = parts[1].lower() if len(parts) > 1 else "kib"
                        if unit.startswith("m"):
                            val *= 1024
                        elif unit.startswith("g"):
                            val *= 1024 * 1024
                        elif unit in ("b", "bytes"):
                            val //= 1024
                        vram_kib = val
            if cid is not None and vram_kib is not None:
                clients[cid] = max(clients.get(cid, 0), vram_kib)
    return sum(clients.values()) / 1024.0


class ResourceMonitor:
    """Background poller for card sysfs VRAM, amdgpu fdinfo VRAM, host MemAvailable, and RSS."""

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.vram_used_path, self.vram_total_path = find_discrete_gpu_sysfs()
        self.vram_total_mib = read_vram_mib(self.vram_total_path)
        self.pid: int | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.baseline_vram_mib = read_vram_mib(self.vram_used_path)
        self.baseline_mem_avail_mib = read_mem_available_mib()

        # Run-wide extremes
        self.vram_peak_mib = self.baseline_vram_mib
        self.proc_vram_peak_mib = 0.0
        self.rss_peak_mib = 0.0
        self.mem_avail_min_mib = self.baseline_mem_avail_mib

        # Phase-window extremes (resettable per test)
        self.win_vram_peak_mib = self.baseline_vram_mib
        self.win_proc_vram_peak_mib = 0.0
        self.win_rss_peak_mib = 0.0
        self.win_mem_avail_start_mib = self.baseline_mem_avail_mib
        self.win_mem_avail_min_mib = self.baseline_mem_avail_mib

    def start(self, pid: int | None = None) -> None:
        self.pid = pid
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_pid(self, pid: int | None) -> None:
        with self._lock:
            self.pid = pid

    def sample_once(self) -> dict[str, float]:
        vram = read_vram_mib(self.vram_used_path)
        mem_avail = read_mem_available_mib()
        with self._lock:
            pid = self.pid
        proc_vram = read_proc_vram_fdinfo_mib(pid) if pid else 0.0
        rss = read_proc_rss_mib(pid) if pid else 0.0
        with self._lock:
            self.vram_peak_mib = max(self.vram_peak_mib, vram)
            self.proc_vram_peak_mib = max(self.proc_vram_peak_mib, proc_vram)
            self.rss_peak_mib = max(self.rss_peak_mib, rss)
            if mem_avail > 0:
                self.mem_avail_min_mib = min(self.mem_avail_min_mib, mem_avail)

            self.win_vram_peak_mib = max(self.win_vram_peak_mib, vram)
            self.win_proc_vram_peak_mib = max(self.win_proc_vram_peak_mib, proc_vram)
            self.win_rss_peak_mib = max(self.win_rss_peak_mib, rss)
            if mem_avail > 0:
                self.win_mem_avail_min_mib = min(self.win_mem_avail_min_mib, mem_avail)
        return {
            "vram_mib": round(vram, 1),
            "proc_vram_mib": round(proc_vram, 1),
            "rss_mib": round(rss, 1),
            "mem_avail_mib": round(mem_avail, 1),
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def reset_window(self) -> dict[str, float]:
        snap = self.sample_once()
        with self._lock:
            self.win_vram_peak_mib = snap["vram_mib"]
            self.win_proc_vram_peak_mib = snap["proc_vram_mib"]
            self.win_rss_peak_mib = snap["rss_mib"]
            self.win_mem_avail_start_mib = snap["mem_avail_mib"]
            self.win_mem_avail_min_mib = snap["mem_avail_mib"]
        return snap

    def window_summary(self) -> dict[str, float]:
        self.sample_once()
        with self._lock:
            delta_mib = max(0.0, self.win_mem_avail_start_mib - self.win_mem_avail_min_mib)
            return {
                "vram_peak_mib": round(self.win_vram_peak_mib, 1),
                "proc_vram_peak_mib": round(self.win_proc_vram_peak_mib, 1),
                "rss_peak_mib": round(self.win_rss_peak_mib, 1),
                "mem_avail_start_mib": round(self.win_mem_avail_start_mib, 1),
                "mem_avail_min_mib": round(self.win_mem_avail_min_mib, 1),
                "mem_avail_delta_mib": round(delta_mib, 1),
                "mem_avail_delta_gb": round(delta_mib * 1048576.0 / 1e9, 2),
            }

    def run_summary(self) -> dict[str, float]:
        self.sample_once()
        with self._lock:
            delta_mib = max(0.0, self.baseline_mem_avail_mib - self.mem_avail_min_mib)
            return {
                "vram_total_mib": round(self.vram_total_mib, 1),
                "vram_before_load_mib": round(self.baseline_vram_mib, 1),
                "vram_peak_mib": round(self.vram_peak_mib, 1),
                "proc_vram_peak_mib": round(self.proc_vram_peak_mib, 1),
                "rss_peak_mib": round(self.rss_peak_mib, 1),
                "mem_avail_before_mib": round(self.baseline_mem_avail_mib, 1),
                "mem_avail_min_mib": round(self.mem_avail_min_mib, 1),
                "mem_avail_delta_mib": round(delta_mib, 1),
                "mem_avail_delta_gb": round(delta_mib * 1048576.0 / 1e9, 2),
            }

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# TabbyAPI log parser
# ---------------------------------------------------------------------------


def _unwrap_tabby_log(text: str) -> list[str]:
    """Re-join Rich-wrapped continuation lines (indented by 10+ spaces)."""
    lines: list[str] = []
    for raw in text.splitlines():
        if re.match(r"^\s{10,}\S", raw) and lines:
            lines[-1] = lines[-1].rstrip() + " " + raw.strip()
        else:
            lines.append(raw)
    return lines


def parse_tabby_log(log_path: Path, start_offset: int = 0) -> dict[str, Any]:
    """Parse TabbyAPI server log from byte offset `start_offset` to EOF."""
    if not log_path.is_file():
        return {"end_offset": start_offset, "completions": [], "failed_allocs": 0}
    with open(log_path, "rb") as f:
        f.seek(start_offset)
        raw = f.read()
        end_offset = f.tell()
    text = raw.decode("utf-8", errors="replace")
    lines = _unwrap_tabby_log(text)

    completions: list[dict[str, Any]] = []
    draft_acc_total = 0
    draft_try_total = 0
    failed_allocs = 0
    insufficient_vram = False
    load_time_s = None
    cpu_moe_worker = None

    comp_re = re.compile(
        r"#(?P<id>\d+)\s+chat/completions:\s+(?P<gen>[\d,]+)\s+tokens generated at\s+(?P<tps>[\d.]+)\s+T/s"
    )
    draft_re = re.compile(r"draft\s+(?P<acc>\d+)/(?P<tot>\d+)\s+accepted\s+\((?P<pct>[\d.]+)%\)")
    load_re = re.compile(r"Model loaded in\s+([\d.]+)\s+s")
    oom_re = re.compile(r"(out of memory|failed allocation|alloc_retries|hipErrorOutOfMemory)", re.IGNORECASE)

    for line in lines:
        if "Insufficient VRAM in split" in line:
            insufficient_vram = True
        if oom_re.search(line):
            failed_allocs += 1
        ml = load_re.search(line)
        if ml:
            load_time_s = float(ml.group(1))
        if "CPU MoE worker started:" in line:
            cpu_moe_worker = line.split("CPU MoE worker started:", 1)[1].strip()
        mc = comp_re.search(line)
        if mc:
            rec: dict[str, Any] = {
                "req_id": int(mc.group("id")),
                "gen_tokens": int(mc.group("gen").replace(",", "")),
                "server_tps": float(mc.group("tps")),
            }
            md = draft_re.search(line)
            if md:
                acc = int(md.group("acc"))
                tot = int(md.group("tot"))
                rec["draft_accepted"] = acc
                rec["draft_total"] = tot
                rec["draft_accept_pct"] = float(md.group("pct"))
                draft_acc_total += acc
                draft_try_total += tot
            completions.append(rec)

    overall_draft_pct = (
        round(100.0 * draft_acc_total / draft_try_total, 1) if draft_try_total > 0 else None
    )
    return {
        "end_offset": end_offset,
        "completions": completions,
        "draft_accepted_total": draft_acc_total,
        "draft_tried_total": draft_try_total,
        "draft_accept_pct": overall_draft_pct,
        "failed_allocs": failed_allocs,
        "insufficient_vram": insufficient_vram,
        "load_time_s": load_time_s,
        "cpu_moe_worker": cpu_moe_worker,
    }


# ---------------------------------------------------------------------------
# Config builder & TabbyAPI lifecycle manager
# ---------------------------------------------------------------------------


def build_qwen4_config(
    *,
    port: int,
    models_dir: Path,
    model_name: str,
    split: int = 96,
    draft: str = "dflash2",
    draft_model_name: str = DEFAULT_DRAFT_NAME,
    draft_models_dir: Path | None = None,
    ngram_ram: bool = False,
    ctx_k: int = 256,
    batch_size: int = 4,
    cache_mode: str = "Q4",
    chunk_size: int = 1024,
    cpu_moe_threads: int | None = None,
    cpu_moe_pinned_arena: bool | None = None,
    base_config_path: Path | None = None,
) -> str:
    """Render a self-contained TabbyAPI YAML config for Qwen4-35B-A3B."""
    cache_size = ctx_k * 1024
    max_seq_len = cache_size - 256

    # Optional load of extra keys from base config if yaml is available, while enforcing our overrides.
    base: dict[str, Any] = {}
    if base_config_path and base_config_path.is_file():
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base = loaded
        except Exception:
            base = {}

    cfg: dict[str, Any] = {
        "network": {
            **(base.get("network") or {}),
            "host": "127.0.0.1",
            "port": int(port),
            "disable_auth": True,
            "api_servers": ["OAI"],
        },
        "logging": {
            **(base.get("logging") or {}),
            "log_prompt": False,
            "log_generation_params": False,
            "log_requests": False,
            "log_auth_keys": False,
        },
        "model": {
            **(base.get("model") or {}),
            "model_dir": str(models_dir),
            "model_name": model_name,
            "backend": "exllamav3",
            "max_seq_len": max_seq_len,
            "cache_size": cache_size,
            "cache_mode": cache_mode,
            "gpu_split_auto": True,
            "autosplit_reserve": [768],
            "chunk_size": int(chunk_size),
            "max_batch_size": int(batch_size),
            "ngram_ram": bool(ngram_ram),
            "cpu_moe_offload_layers": 0,
            "cpu_moe_split_experts": int(split),
            "cpu_moe_pinned_arena": (
                bool(cpu_moe_pinned_arena)
                if cpu_moe_pinned_arena is not None
                else os.environ.get("BENCH_PINNED", "0") == "1"
            ),
            "vision": True,
            "vision_offload": True,
            "reasoning": True,
            "reasoning_start_token": "<think>",
            "reasoning_end_token": "</think>",
            "tool_format": "qwen3_coder",
            "prompt_template": "qwen4-effort-aliases",
        },
        "memory": {
            **(base.get("memory") or {}),
            "sysmem_recurrent_cache": 4096,
        },
    }
    if cpu_moe_threads is not None:
        cfg["model"]["cpu_moe_threads"] = int(cpu_moe_threads)
    else:
        cfg["model"].pop("cpu_moe_threads", None)

    # Same draft_model sections as serve/config.qwen4.yml (dflash2) and DRAFT=mtp / DRAFT=none in run_tabby_qwen4.sh
    if draft == "dflash2":
        cfg["draft_model"] = {
            "draft_mode": "model",
            "draft_model_dir": str(draft_models_dir or models_dir),
            "draft_model_name": draft_model_name,
            "draft_cache_mode": cache_mode,
            "draft_num_tokens": 7,
            "draft_max_rows": 16,
        }
    elif draft == "mtp":
        cfg["draft_model"] = {
            "draft_mode": "mtp",
            "draft_cache_mode": cache_mode,
            "draft_num_tokens": 2,
            "draft_max_rows": 0,
        }
    elif draft == "none":
        cfg["draft_model"] = {
            "draft_mode": "disabled",
            "draft_cache_mode": cache_mode,
            "draft_num_tokens": 2,
            "draft_max_rows": 0,
        }
    else:
        raise ValueError(f"Unsupported draft mode for Qwen4: {draft!r} (expected one of {DRAFT_MODES})")

    try:
        import yaml  # type: ignore

        return yaml.safe_dump(cfg, sort_keys=False)
    except Exception:
        # Pure-stdlib YAML fallback for 2-level dict
        lines: list[str] = []
        for section, kv in cfg.items():
            lines.append(f"{section}:")
            for k, v in kv.items():
                if isinstance(v, bool):
                    sv = "true" if v else "false"
                elif isinstance(v, (int, float)):
                    sv = str(v)
                elif isinstance(v, list):
                    sv = json.dumps(v)
                else:
                    sv = json.dumps(str(v))
                lines.append(f"  {k}: {sv}")
            lines.append("")
        return "\n".join(lines)


def build_runtime_env(
    *,
    exl3_tree: Path,
    tabby_tree: Path,
    venv: Path,
    deps_dir: Path,
    tuning: int = 1,
) -> dict[str, str]:
    """Construct the exact RDNA4 runtime environment matching recipe-qwen4/setup/env.sh."""
    env = os.environ.copy()
    env["EXL3_TREE"] = str(exl3_tree)
    env["TABBY_TREE"] = str(tabby_tree)
    env["VENV"] = str(venv)
    env["DEPS_DIR"] = str(deps_dir)
    env["PYTHONPATH"] = str(exl3_tree)
    env["HIP_VISIBLE_DEVICES"] = env.get("HIP_VISIBLE_DEVICES", "0")
    env["ROCM_HOME"] = env.get("ROCM_HOME", "/usr")
    env["ROCM_PATH"] = env.get("ROCM_PATH", "/usr")
    env["CC"] = env.get("CC", "gcc")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    env["TABBY_LOG_CONSOLE_WIDTH"] = "240"

    cpath_prefix = f"{deps_dir}/usr/include:{deps_dir}/usr/include/python3.12"
    env["CPATH"] = f"{cpath_prefix}:{env['CPATH']}" if env.get("CPATH") else cpath_prefix

    venv_bin = str(venv / "bin")
    env["VIRTUAL_ENV"] = str(venv)
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"

    env["EXL3_TUNING"] = str(tuning)
    if tuning == 0:
        env["EXL3_GEMV_WMMA"] = "0"
        env["EXL3_GEMV_MAX_M"] = "8"
        env["EXL3_BC_MLP_MAX_ROWS"] = "8"
        env["EXL3_DEC_GROUP"] = "0"
        env["EXL3_DEC_Q4W"] = "0"
        for k in ("EXL3_DEC_WARPS", "EXL3_DEC_BLOCK_N", "EXL3_DEC_STAGES", "EXL3_DEC_SPLIT_MULT"):
            env.pop(k, None)
    else:
        env["EXL3_GEMV_WMMA"] = "1"
        env["EXL3_DEC_GROUP"] = "1"
        env["EXL3_DEC_WARPS"] = "4"
        env["EXL3_DEC_BLOCK_N"] = "16"
        env["EXL3_DEC_Q4W"] = "1"
        env["EXL3_DEC_STAGES"] = "2"
        for k in ("EXL3_GEMV_MAX_M", "EXL3_BC_MLP_MAX_ROWS", "EXL3_DEC_SPLIT_MULT"):
            env.pop(k, None)

    return env


class ServerSession:
    """Manages an isolated TabbyAPI server process (+ optional VRAM ballast) and resource monitor."""

    def __init__(
        self,
        *,
        label: str,
        run_dir: Path,
        port: int,
        exl3_tree: Path,
        tabby_tree: Path,
        launcher: Path,
        venv: Path,
        deps_dir: Path,
        models_dir: Path,
        model_name: str,
        base_config: Path | None,
        split: int = 96,
        draft: str = "dflash2",
        draft_model_name: str = DEFAULT_DRAFT_NAME,
        ngram_ram: bool = False,
        ctx_k: int = 256,
        batch_size: int = 4,
        tuning: int = 1,
        ballast_mib: int = 0,
        direct: bool = False,
        ready_timeout_s: int = 300,
    ):
        self.label = label
        self.run_dir = run_dir
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.exl3_tree = exl3_tree
        self.tabby_tree = tabby_tree
        self.launcher = launcher
        self.venv = venv
        self.deps_dir = deps_dir
        self.models_dir = models_dir
        self.model_name = model_name
        self.base_config = base_config
        self.split = split
        self.draft = draft
        self.draft_model_name = draft_model_name
        self.ngram_ram = ngram_ram
        self.ctx_k = ctx_k
        self.batch_size = batch_size
        self.tuning = tuning
        self.ballast_mib = ballast_mib
        self.direct = direct
        self.ready_timeout_s = ready_timeout_s

        self.config_path = run_dir / f"{label}.config.yml"
        self.log_path = run_dir / f"{label}.server.log"
        self.ballast_log_path = run_dir / f"{label}.ballast.log"
        self.pidfile = run_dir / f"{label}.tabby.pid"

        self.proc: subprocess.Popen | None = None
        self.ballast_proc: subprocess.Popen | None = None
        self._logf = None
        self._ballast_logf = None
        self.mon = ResourceMonitor(interval_s=0.25)

        self.launch_mode = ""
        self.loaded = False
        self.load_s: float | None = None
        self.load_error: str | None = None
        self.vram_before_ballast_mib: float = 0.0
        self.vram_after_ballast_mib: float = 0.0
        self.vram_after_load_mib: float = 0.0
        self.proc_vram_after_load_mib: float = 0.0
        self.rss_after_load_mib: float = 0.0
        self.mem_avail_after_load_mib: float = 0.0

    def _start_ballast(self) -> None:
        self.vram_before_ballast_mib = read_vram_mib(self.mon.vram_used_path)
        if self.ballast_mib <= 0:
            self.vram_after_ballast_mib = self.vram_before_ballast_mib
            return
        py = str(self.venv / "bin" / "python")
        env = os.environ.copy()
        env["HIP_VISIBLE_DEVICES"] = env.get("HIP_VISIBLE_DEVICES", "0")
        self._ballast_logf = open(self.ballast_log_path, "w", encoding="utf-8")
        self.ballast_proc = subprocess.Popen(
            [py, os.path.abspath(__file__), "--_ballast-mib", str(self.ballast_mib)],
            stdout=self._ballast_logf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 90:
            if self.ballast_proc.poll() is not None:
                break
            self._ballast_logf.flush()
            try:
                txt = self.ballast_log_path.read_text(encoding="utf-8", errors="ignore")
                if "BALLAST_READY" in txt:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.25)
        if not ready:
            tail = self.ballast_log_path.read_text(encoding="utf-8", errors="ignore")[-1000:]
            raise RuntimeError(f"Ballast ({self.ballast_mib} MiB) failed to initialize: {tail}")
        self.vram_after_ballast_mib = read_vram_mib(self.mon.vram_used_path)
        print(
            f"[{self.label}] Ballast holding {self.ballast_mib} MiB "
            f"(card VRAM {self.vram_before_ballast_mib:.0f} -> {self.vram_after_ballast_mib:.0f} MiB)",
            flush=True,
        )

    def start(self) -> bool:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._start_ballast()
        # Capture baseline right before server starts (after ballast if active)
        self.mon = ResourceMonitor(interval_s=0.25)

        cfg_text = build_qwen4_config(
            port=self.port,
            models_dir=self.models_dir,
            model_name=self.model_name,
            split=self.split,
            draft=self.draft,
            draft_model_name=self.draft_model_name,
            ngram_ram=self.ngram_ram,
            ctx_k=self.ctx_k,
            batch_size=self.batch_size,
            base_config_path=self.base_config,
        )
        self.config_path.write_text(cfg_text, encoding="utf-8")

        env = build_runtime_env(
            exl3_tree=self.exl3_tree,
            tabby_tree=self.tabby_tree,
            venv=self.venv,
            deps_dir=self.deps_dir,
            tuning=self.tuning,
        )
        env["TABBY_PIDFILE"] = str(self.pidfile)

        use_launcher = (
            not self.direct
            and self.launcher.is_file()
            and os.access(self.launcher, os.X_OK)
            and (self.tabby_tree / "config.yml").is_file()
        )

        self._logf = open(self.log_path, "w", encoding="utf-8")
        if use_launcher:
            self.launch_mode = f"launcher:{self.launcher}"
            env["QWEN4_CONFIG"] = str(self.config_path)
            for k in ("SPLIT", "DRAFT", "NGRAM_RAM", "CTX", "BATCH"):
                env.pop(k, None)
            cmd = [str(self.launcher)]
            cwd = str(self.launcher.parent.parent)
        else:
            self.launch_mode = "direct:main.py"
            py = str(self.venv / "bin" / "python")
            cmd = [py, "main.py", "--config", str(self.config_path)]
            cwd = str(self.tabby_tree)

        print(
            f"[{self.label}] Starting TabbyAPI ({self.launch_mode}) on {self.base_url} | "
            f"split={self.split} draft={self.draft} ngram_ram={self.ngram_ram} "
            f"ctx={self.ctx_k}k batch={self.batch_size} tuning={self.tuning} ballast={self.ballast_mib}MiB",
            flush=True,
        )
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=self._logf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        self.mon.start(self.proc.pid)

        ready = False
        while time.monotonic() - t0 < self.ready_timeout_s:
            if self.proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=2) as r:
                    data = json.loads(r.read())
                    if data.get("data"):
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.0)

        self.load_s = round(time.monotonic() - t0, 2)
        if not ready:
            self.loaded = False
            self._logf.flush()
            tail = self.log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
            if "Insufficient VRAM in split" in tail:
                self.load_error = "Insufficient VRAM in split"
            elif self.proc.poll() is not None:
                self.load_error = f"exited with code {self.proc.returncode}"
            else:
                self.load_error = f"timed out after {self.ready_timeout_s}s"
            print(f"[{self.label}] FAILED TO LOAD ({self.load_error})", flush=True)
            return False

        self.loaded = True
        snap = self.mon.sample_once()
        self.vram_after_load_mib = snap["vram_mib"]
        self.proc_vram_after_load_mib = snap["proc_vram_mib"]
        self.rss_after_load_mib = snap["rss_mib"]
        self.mem_avail_after_load_mib = snap["mem_avail_mib"]
        print(
            f"[{self.label}] READY in {self.load_s:.1f}s | "
            f"card VRAM {self.vram_after_load_mib:.0f} MiB | fdinfo {self.proc_vram_after_load_mib:.0f} MiB | "
            f"RSS {self.rss_after_load_mib:.0f} MiB | MemAvail {self.mem_avail_after_load_mib:.0f} MiB",
            flush=True,
        )
        return True

    def stop(self) -> None:
        self.mon.stop()
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None
        if self._logf is not None:
            try:
                self._logf.flush()
                self._logf.close()
            except Exception:
                pass
            self._logf = None

        if self.ballast_proc is not None:
            try:
                os.killpg(self.ballast_proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception:
                try:
                    self.ballast_proc.terminate()
                except Exception:
                    pass
            try:
                self.ballast_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.ballast_proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            self.ballast_proc = None
        if self._ballast_logf is not None:
            try:
                self._ballast_logf.close()
            except Exception:
                pass
            self._ballast_logf = None

    def log_offset(self) -> int:
        if self._logf is not None:
            self._logf.flush()
        return self.log_path.stat().st_size if self.log_path.is_file() else 0

    def parse_log_since(self, offset: int) -> dict[str, Any]:
        if self._logf is not None:
            self._logf.flush()
        return parse_tabby_log(self.log_path, start_offset=offset)

    def load_telemetry(self) -> dict[str, Any]:
        run = self.mon.run_summary()
        full_log = self.parse_log_since(0)
        return {
            "launch_mode": self.launch_mode,
            "loaded": self.loaded,
            "load_s": self.load_s,
            "load_error": self.load_error,
            "ballast_mib": self.ballast_mib,
            "vram_before_ballast_mib": round(self.vram_before_ballast_mib, 1),
            "vram_after_ballast_mib": round(self.vram_after_ballast_mib, 1),
            "vram_after_load_mib": round(self.vram_after_load_mib, 1),
            "proc_vram_after_load_mib": round(self.proc_vram_after_load_mib, 1),
            "rss_after_load_mib": round(self.rss_after_load_mib, 1),
            "mem_avail_after_load_mib": round(self.mem_avail_after_load_mib, 1),
            "vram_peak_mib": run["vram_peak_mib"],
            "proc_vram_peak_mib": run["proc_vram_peak_mib"],
            "rss_peak_mib": run["rss_peak_mib"],
            "mem_avail_before_mib": run["mem_avail_before_mib"],
            "mem_avail_min_mib": run["mem_avail_min_mib"],
            "mem_avail_delta_mib": run["mem_avail_delta_mib"],
            "mem_avail_delta_gb": run["mem_avail_delta_gb"],
            "pytorch_failed_allocs": full_log["failed_allocs"],
            "cpu_moe_worker": full_log["cpu_moe_worker"],
            "log_path": str(self.log_path),
            "config_path": str(self.config_path),
        }

    def __enter__(self) -> "ServerSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Tokenizer & HTTP API helpers
# ---------------------------------------------------------------------------


class LocalTokenizer:
    """Wraps HuggingFace tokenizers (fast local) with fallback to TabbyAPI /v1/token/encode."""

    def __init__(self, model_dir: Path, base_url: str | None = None):
        self.base_url = base_url
        self._tok = None
        tok_file = model_dir / "tokenizer.json"
        if tok_file.is_file():
            try:
                from tokenizers import Tokenizer  # type: ignore

                self._tok = Tokenizer.from_file(str(tok_file))
            except Exception:
                self._tok = None

    def encode_ids(self, text: str) -> list[int]:
        if self._tok is not None:
            return list(self._tok.encode(text, add_special_tokens=False).ids)
        if self.base_url:
            data = http_post_json(
                f"{self.base_url}/v1/token/encode",
                {"text": text, "add_bos_token": False},
                timeout=300,
            )
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return tokens
            length = int(data.get("length", 0))
            return list(range(length))
        # Rough fallback if neither is available
        return list(range(max(1, len(text) // 4)))

    def count(self, text: str) -> int:
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False).ids)
        if self.base_url:
            data = http_post_json(
                f"{self.base_url}/v1/token/encode",
                {"text": text, "add_bos_token": False},
                timeout=300,
            )
            return int(data["length"])
        return max(1, len(text) // 4)


def http_post_json(url: str, payload: dict[str, Any], timeout: int = 3600) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def chat_nonstream(
    base_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    extra: dict[str, Any] | None = None,
    timeout: int = 3600,
) -> tuple[dict[str, Any], float]:
    body: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if extra:
        body.update(extra)
    t0 = time.monotonic()
    resp = http_post_json(f"{base_url}/v1/chat/completions", body, timeout=timeout)
    dt = time.monotonic() - t0
    return resp, dt


def chat_stream(
    base_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    extra: dict[str, Any] | None = None,
    timeout: int = 3600,
) -> dict[str, Any]:
    """Stream SSE chat completion and return timing, content, reasoning, tool_calls, and usage."""
    body: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first: float | None = None
    content = ""
    reasoning = ""
    roles_seen: list[str] = []
    finish_reason = None
    usage: dict[str, Any] = {}
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as r:
        status = getattr(r, "status", 200)
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ch = json.loads(line[5:].strip())
            chunks += 1
            if ch.get("usage"):
                usage = ch["usage"]
            if not ch.get("choices"):
                continue
            c0 = ch["choices"][0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            if delta.get("role"):
                roles_seen.append(delta["role"])
            c_piece = delta.get("content") or ""
            r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c_piece or r_piece or delta.get("tool_calls"):
                if t_first is None:
                    t_first = time.monotonic()
            content += c_piece
            reasoning += r_piece
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_calls_acc.setdefault(
                    idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    t_end = time.monotonic()
    tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    return {
        "http_status": status,
        "chunks": chunks,
        "ttft_s": round(t_first - t0, 3) if t_first is not None else None,
        "decode_s": round(t_end - t_first, 3) if t_first is not None else None,
        "wall_s": round(t_end - t0, 3),
        "content": content,
        "reasoning": reasoning,
        "roles_seen": roles_seen,
        "finish_reason": finish_reason,
        "tool_calls": tool_calls,
        "usage": usage,
    }


def extract_draft_stats(usage: dict[str, Any], log_slice: dict[str, Any] | None = None) -> dict[str, Any]:
    det = usage.get("completion_tokens_details") or {}
    acc = det.get("accepted_prediction_tokens")
    rej = det.get("rejected_prediction_tokens")
    if acc is not None and rej is not None and (acc + rej) > 0:
        return {
            "draft_accepted": int(acc),
            "draft_rejected": int(rej),
            "draft_accept_pct": round(100.0 * acc / (acc + rej), 1),
            "draft_source": "api",
        }
    if log_slice and log_slice.get("draft_tried_total", 0) > 0:
        acc_l = int(log_slice["draft_accepted_total"])
        tot_l = int(log_slice["draft_tried_total"])
        return {
            "draft_accepted": acc_l,
            "draft_rejected": tot_l - acc_l,
            "draft_accept_pct": round(100.0 * acc_l / tot_l, 1),
            "draft_source": "tabby_log",
        }
    return {
        "draft_accepted": None,
        "draft_rejected": None,
        "draft_accept_pct": None,
        "draft_source": None,
    }


def warmup_server(base_url: str, model_name: str) -> None:
    chat_nonstream(
        base_url,
        model_name,
        [{"role": "user", "content": "Say hi."}],
        max_tokens=16,
        extra={"temperature": 0, "reasoning_effort": "off"},
        timeout=180,
    )


# ---------------------------------------------------------------------------
# Diverse non-repetitive prose/code filler generator for long-context needles
# ---------------------------------------------------------------------------

_SERVICES = [
    "ingest-gateway", "shard-router", "kv-compactor", "billing-ledger", "metrics-relay",
    "auth-broker", "search-ranker", "artifact-mirror", "stream-mux", "scheduler-core",
    "checkpoint-sync", "edge-proxy", "policy-engine", "telemetry-sink", "batch-worker",
]
_REGIONS = ["us-west-2", "eu-central-1", "ap-northeast-1", "us-east-1", "eu-north-1", "sa-east-1"]
_SUBSYSTEMS = [
    "page-cache", "ring-queue", "raft-log", "bloom-filter", "connection-pool",
    "tls-handshake", "grpc-codec", "wal-flusher", "zstd-frame", "epoll-loop",
    "numa-balancer", "slab-allocator", "merkle-tree", "crc32c-verifier", "lease-manager",
]
_ADJECTIVES = [
    "transient", "elevated", "asymmetric", "bursty", "monotone", "backpressured",
    "stale", "fragmented", "coalesced", "throttled", "pinned", "deferred",
    "skewed", "rebalanced", "saturated", "quiescent", "opportunistic", "deterministic",
]
_ACTIONS = [
    "drained standby replicas", "rotated ephemeral signing keys", "compacted L2 SSTables",
    "raised worker queue watermark", "evicted cold descriptor pages", "replayed WAL segment",
    "pinned NUMA memory zones", "adjusted exponential backoff jitter", "flushed write-behind buffers",
    "rebuilt inverted postings list", "verified checksum manifests", "re-sharded hot key ranges",
    "trimmed idle keepalive sockets", "switched primary failover lease", "pruned orphaned snapshots",
]
_CODENAMES = [
    "PELICAN", "ORCHID", "GRANITE", "FALCON", "COBALT", "MERCURY",
    "BASALT", "JUNIPER", "QUARTZ", "SOLSTICE", "HARBOR", "ZENITH",
]
_PROSE_WORDS = (
    "harbor glacier timber compass lantern meridian cedar canyon meadow archive "
    "foundry ballast quarry aqueduct trestle kiln orchard viaduct beacon estuary "
    "lattice prism anvil spindle chronicle ledger treatise folio cistern terrace "
    "monolith ridge summit valley plateau delta reef fjord cavern alcove spire "
    "pendulum sextant astrolabe barometer caliper turbine flywheel piston valve gasket"
).split()


def _make_diverse_block(idx: int, rng: random.Random, salt: str) -> str:
    """Generate one varied, low-repetition paragraph (rotating across 5 distinct domains)."""
    kind = idx % 5
    if kind == 0:
        # Incident / SRE telemetry report
        svc = rng.choice(_SERVICES)
        reg = rng.choice(_REGIONS)
        sub = rng.choice(_SUBSYSTEMS)
        adj = rng.choice(_ADJECTIVES)
        act = rng.choice(_ACTIONS)
        p99 = round(rng.uniform(4.2, 418.9), 2)
        qps = rng.randint(120, 48900)
        sha = f"{rng.getrandbits(32):08x}"
        return (
            f"[INC-{idx:05d} {salt}] During window {rng.randint(0,23):02d}:{rng.randint(0,59):02d} UTC in {reg}, "
            f"service `{svc}` observed {adj} latency on {sub} (p99={p99} ms at {qps} req/s, build {sha}). "
            f"Operators {act}, lowering retry amplification from {rng.uniform(1.1, 4.9):.2f}x to "
            f"{rng.uniform(1.0, 1.09):.2f}x across {rng.randint(3, 64)} shards."
        )
    elif kind == 1:
        # Realistic Python snippet
        fn = f"compute_{rng.choice(_PROSE_WORDS)}_{idx}"
        v1, v2, v3 = rng.sample(_PROSE_WORDS, 3)
        scale = round(rng.uniform(0.15, 9.75), 3)
        limit = rng.randint(16, 4096)
        return (
            f"```python\n"
            f"def {fn}(items: list[float], bias: float = {scale}) -> tuple[float, int]:\n"
            f'    """Aggregate {v1} readings for batch {idx} ({salt}) capped at {limit}."""\n'
            f"    {v2}_acc, {v3}_cnt = 0.0, 0\n"
            f"    for val in items[:{limit}]:\n"
            f"        if val > bias:\n"
            f"            {v2}_acc += (val - bias) * {round(rng.uniform(0.5, 2.5), 2)}\n"
            f"            {v3}_cnt += 1\n"
            f"    return ({v2}_acc / max({v3}_cnt, 1)), {v3}_cnt\n"
            f"```"
        )
    elif kind == 2:
        # Architecture / RFC note with varied vocabulary
        words = " ".join(rng.sample(_PROSE_WORDS, 14))
        rfc = rng.randint(100, 9999)
        sub1, sub2 = rng.sample(_SUBSYSTEMS, 2)
        return (
            f"RFC-{rfc} (note {idx}, ref {salt}): Reconciling `{sub1}` with `{sub2}` requires bounding "
            f"tail allocations under {rng.randint(64, 1536)} MiB while preserving deterministic ordering. "
            f"Field vocabulary audit: {words}. Measured throughput changed by "
            f"{rng.uniform(-12.4, 38.7):+.1f}% on node-{rng.randint(1, 99):02d}."
        )
    elif kind == 3:
        # SQL / Rust / Go mixed snippet
        tbl = f"{rng.choice(_PROSE_WORDS)}_events_{idx}"
        col = rng.choice(_PROSE_WORDS)
        days = rng.randint(1, 90)
        thresh = rng.randint(50, 5000)
        return (
            f"```sql\n"
            f"-- Audit query {idx} ({salt}) for {rng.choice(_REGIONS)}\n"
            f"SELECT tenant_id, COUNT(*) AS hits, AVG({col}_ms) AS mean_ms\n"
            f"FROM {tbl}\n"
            f"WHERE recorded_at >= NOW() - INTERVAL '{days} days' AND {col}_ms > {thresh}\n"
            f"GROUP BY tenant_id ORDER BY hits DESC LIMIT {rng.randint(5, 50)};\n"
            f"```"
        )
    else:
        # Release changelog / benchmark measurement entry
        svc = rng.choice(_SERVICES)
        ver = f"v{rng.randint(1,9)}.{rng.randint(0,29)}.{rng.randint(0,40)}"
        sub = rng.choice(_SUBSYSTEMS)
        return (
            f"Changelog {svc} {ver} (entry #{idx}, tag {salt}): Replaced synchronous mutex in {sub} "
            f"with lock-free ring slots (capacity {2 ** rng.randint(6, 14)}), cutting tail stalls by "
            f"{rng.randint(11, 79)}% and reducing RSS by {rng.randint(18, 640)} MiB on "
            f"{rng.choice(['x86_64', 'aarch64'])} hosts."
        )


def build_diverse_needle_prompt(
    target_tokens: int,
    tok: LocalTokenizer,
    seed: int,
    needle_fraction: float = 0.5,
    decode_code_after: bool = True,
) -> tuple[str, str, int]:
    """Build a diverse, low-repetition prompt sized near `target_tokens` with a fresh vault code."""
    rng = random.Random(seed)
    salt = secrets.token_hex(3)
    code = f"{rng.randint(1000, 9999)}-{rng.choice(_CODENAMES)}-{rng.randint(100, 999)}"
    needle = (
        f"=== VERIFIED ARCHIVE RECORD ===\n"
        f"The authoritative secret vault passcode for this dossier is: {code}\n"
        f"Record integrity token: {salt}-{rng.randint(100000, 999999)}.\n"
        f"==============================="
    )
    if decode_code_after:
        ask = (
            "\n\nTask:\n"
            "1. On the very first line of your reply, output ONLY the exact secret vault passcode from the "
            "archive above (no prefix, no quotes, no extra text on line 1).\n"
            "2. Starting on line 2, write a concise Python implementation of a fixed-capacity ring buffer "
            "class with push, pop, peek, and __len__, including type hints and brief unit tests."
        )
    else:
        ask = (
            "\n\nWhat is the exact secret vault passcode recorded in the archive above? "
            "Reply with ONLY the passcode and nothing else."
        )

    # Calibrate average tokens per diverse block using 40 sample blocks
    sample_blocks = [_make_diverse_block(i, random.Random(seed + 100000 + i), salt) for i in range(40)]
    per_block = tok.count("\n\n".join(sample_blocks)) / len(sample_blocks)
    overhead = tok.count(needle + "\n\n" + ask) + 32
    est_n = max(10, int((target_tokens - overhead) / max(per_block, 1.0)))

    blocks = [_make_diverse_block(i, rng, salt) for i in range(est_n)]
    pos = max(1, min(len(blocks) - 1, int(len(blocks) * needle_fraction)))
    blocks.insert(pos, needle)

    def _render(blks: list[str]) -> str:
        return "\n\n".join(blks) + ask

    text = _render(blocks)
    n_tok = tok.count(text)

    # Refine within +/- 1.5% (or <= target_tokens + 200) without exceeding target dramatically
    for _ in range(8):
        diff = target_tokens - n_tok
        if abs(diff) <= max(256, int(target_tokens * 0.015)):
            break
        delta_blocks = int(diff / max(per_block, 1.0))
        if delta_blocks == 0:
            break
        if delta_blocks > 0:
            extra = [_make_diverse_block(len(blocks) + j, rng, salt) for j in range(delta_blocks)]
            blocks.extend(extra)
        else:
            drop = min(-delta_blocks, max(0, len(blocks) - pos - 2))
            if drop > 0:
                del blocks[-drop:]
            else:
                break
        text = _render(blocks)
        n_tok = tok.count(text)

    return text, code, n_tok


# ---------------------------------------------------------------------------
# Vision test card generator (dark mode! PIL + pure-Python PNG fallback)
# ---------------------------------------------------------------------------

# Crisp 5x7 pixel font for digits 0-9 (used in pure-Python fallback)
_DIGIT_5X7: dict[str, list[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["01110", "10001", "00001", "00110", "00001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}


def _encode_png_rgb(width: int, height: int, rgb_bytes: bytearray) -> bytes:
    """Minimal pure-Python PNG encoder for 8-bit RGB images."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        raw.extend(rgb_bytes[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + chunk(b"IEND", b"")
    )


def generate_vision_test_card(width: int, height: int, code: str) -> bytes:
    """Generate a crisp dark-mode PNG test card with `code` (4 digits), a red circle, and a blue square."""
    bg = (18, 22, 32)       # #121620 dark background
    fg = (248, 250, 252)    # #F8FAFC crisp white digits
    red = (239, 68, 68)     # #EF4444 bright red circle
    blue = (59, 130, 246)   # #3B82F6 bright blue square

    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore

        img = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(img)

        # Red circle on left third
        r = int(min(width, height) * 0.16)
        cx_l, cy_l = int(width * 0.22), int(height * 0.62)
        draw.ellipse((cx_l - r, cy_l - r, cx_l + r, cy_l + r), fill=red, outline=(255, 180, 180), width=max(2, width // 320))

        # Blue square on right third
        s = int(min(width, height) * 0.30)
        cx_r, cy_r = int(width * 0.78), int(height * 0.62)
        draw.rectangle((cx_r - s // 2, cy_r - s // 2, cx_r + s // 2, cy_r + s // 2), fill=blue, outline=(180, 215, 255), width=max(2, width // 320))

        # Bold high-contrast 4-digit code centered in upper band
        font_size = int(height * 0.30)
        font = None
        for fp in (
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/google-noto/NotoSans-ExtraBold.ttf",
        ):
            if os.path.isfile(fp):
                try:
                    font = ImageFont.truetype(fp, font_size)
                    break
                except Exception:
                    pass
        if font is None:
            try:
                font = ImageFont.load_default(size=font_size)
            except TypeError:
                font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), code, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (width - tw) // 2 - bbox[0]
        ty = int(height * 0.08) - bbox[1]
        draw.text((tx, ty), code, fill=fg, font=font)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        # Pure-Python fallback (no Pillow required)
        buf = bytearray(bg * (width * height))

        def set_px(x: int, y: int, col: tuple[int, int, int]) -> None:
            if 0 <= x < width and 0 <= y < height:
                off = (y * width + x) * 3
                buf[off] = col[0]
                buf[off + 1] = col[1]
                buf[off + 2] = col[2]

        # Red circle
        r = int(min(width, height) * 0.16)
        cx_l, cy_l = int(width * 0.22), int(height * 0.62)
        r2 = r * r
        for y in range(cy_l - r, cy_l + r + 1):
            for x in range(cx_l - r, cx_l + r + 1):
                if (x - cx_l) ** 2 + (y - cy_l) ** 2 <= r2:
                    set_px(x, y, red)

        # Blue square
        s = int(min(width, height) * 0.30)
        cx_r, cy_r = int(width * 0.78), int(height * 0.62)
        for y in range(cy_r - s // 2, cy_r + s // 2):
            for x in range(cx_r - s // 2, cx_r + s // 2):
                set_px(x, y, blue)

        # Crisp scaled 5x7 block digits
        scale = max(6, int(height * 0.28) // 7)
        char_w = 5 * scale
        gap = 2 * scale
        total_w = len(code) * char_w + (len(code) - 1) * gap
        x0 = (width - total_w) // 2
        y0 = int(height * 0.10)
        for idx, ch in enumerate(code):
            glyph = _DIGIT_5X7.get(ch, _DIGIT_5X7["0"])
            gx = x0 + idx * (char_w + gap)
            for row_i, row in enumerate(glyph):
                for col_i, bit in enumerate(row):
                    if bit == "1":
                        for dy in range(scale):
                            for dx in range(scale):
                                set_px(gx + col_i * scale + dx, y0 + row_i * scale + dy, fg)

        return _encode_png_rgb(width, height, buf)


def vision_colour_shape_pairs(text: str) -> set[tuple[str, str]]:
    """Extract (colour, shape) pairs where colour precedes shape within 3 tokens in the same phrase."""
    tokens = re.findall(r"[a-z]+|[^a-z\s]", text.lower())
    out: set[tuple[str, str]] = set()
    for i, w in enumerate(tokens):
        if w not in VISION_COLOURS:
            continue
        for v in tokens[i + 1 : i + 4]:
            if v in VISION_SHAPES:
                out.add((w, VISION_SHAPES[v]))
                break
            if v in VISION_COLOURS or not v.isalpha():
                break
    return out


# ---------------------------------------------------------------------------
# Reusable benchmark primitives
# ---------------------------------------------------------------------------


def run_coding_batch(
    srv: ServerSession,
    n_prompts: int,
    *,
    concurrent_run: bool,
    max_tokens: int = 1000,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run N coding prompts either sequentially or concurrently and return detailed metrics."""
    log_off = srv.log_offset()
    srv.mon.reset_window()
    prompts = [
        f"Write a Python module implementing {TOPICS[i % len(TOPICS)]}, with type hints, docstrings, and a pytest test suite."
        for i in range(n_prompts)
    ]

    def _one(idx: int, prompt: str) -> dict[str, Any]:
        req_off = srv.log_offset() if not concurrent_run else log_off
        try:
            resp, wall_s = chat_nonstream(
                srv.base_url,
                srv.model_name,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                extra={"temperature": temperature, "reasoning_effort": "off"},
            )
            u = resp.get("usage") or {}
            msg = resp["choices"][0]["message"]
            fin = resp["choices"][0].get("finish_reason")
            comp_tok = int(u.get("completion_tokens") or 0)
            per_log = srv.parse_log_since(req_off) if not concurrent_run else None
            draft = extract_draft_stats(u, per_log)
            return {
                "i": idx,
                "topic": TOPICS[idx % len(TOPICS)],
                "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": comp_tok,
                "server_decode_tps": u.get("completion_tokens_per_sec"),
                "server_prefill_tps": u.get("prompt_tokens_per_sec"),
                "wall_s": round(wall_s, 2),
                "wall_tps": round(comp_tok / max(wall_s, 1e-6), 1),
                "finish_reason": fin,
                "content": msg.get("content") or "",
                "pass": comp_tok > 50,
                **draft,
            }
        except Exception as e:
            return {"i": idx, "topic": TOPICS[idx % len(TOPICS)], "error": repr(e)[:300], "pass": False}

    t0 = time.monotonic()
    slots: list[dict[str, Any]] = []
    if not concurrent_run:
        for i, p in enumerate(prompts):
            slots.append(_one(i, p))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_prompts) as ex:
            futs = [ex.submit(_one, i, p) for i, p in enumerate(prompts)]
            slots = sorted((f.result() for f in futs), key=lambda r: r["i"])
    wall = time.monotonic() - t0

    log_slice = srv.parse_log_since(log_off)
    win = srv.mon.window_summary()
    tot_tok = sum(int(r.get("completion_tokens") or 0) for r in slots)
    srv_rates = [r["server_decode_tps"] for r in slots if r.get("server_decode_tps")]
    ok = all(r.get("pass") for r in slots) and len(slots) == n_prompts

    # Strip full text from default summary record (caller can inspect before stripping if needed)
    return {
        "mode": "concurrent" if concurrent_run else "sequential",
        "n": n_prompts,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "wall_s": round(wall, 2),
        "total_completion_tokens": tot_tok,
        "aggregate_wall_tps": round(tot_tok / max(wall, 1e-6), 1),
        "mean_server_tps": round(statistics.mean(srv_rates), 1) if srv_rates else None,
        "median_server_tps": round(statistics.median(srv_rates), 1) if srv_rates else None,
        "draft_accept_pct_log": log_slice["draft_accept_pct"],
        "draft_accepted_log": log_slice["draft_accepted_total"],
        "draft_tried_log": log_slice["draft_tried_total"],
        "failed_allocs": log_slice["failed_allocs"],
        "pass": ok,
        "resources": win,
        "slots": slots,
    }


def run_longctx_needle(
    srv: ServerSession,
    tok: LocalTokenizer,
    target_tokens: int,
    *,
    seed: int,
    max_tokens: int = 400,
    needle_fraction: float = 0.5,
    decode_code_after: bool = True,
) -> dict[str, Any]:
    """Run one streamed long-context diverse needle + decode check."""
    text, code, est_tok = build_diverse_needle_prompt(
        target_tokens,
        tok,
        seed=seed,
        needle_fraction=needle_fraction,
        decode_code_after=decode_code_after,
    )
    log_off = srv.log_offset()
    srv.mon.reset_window()
    try:
        st = chat_stream(
            srv.base_url,
            srv.model_name,
            [{"role": "user", "content": text}],
            max_tokens=max_tokens,
            extra={"temperature": 0, "reasoning_effort": "off"},
            timeout=3600,
        )
    except Exception as e:
        return {
            "target_tokens": target_tokens,
            "est_prompt_tokens": est_tok,
            "expected_code": code,
            "error": repr(e)[:300],
            "recall": False,
            "resources": srv.mon.window_summary(),
            "failed_allocs": srv.parse_log_since(log_off)["failed_allocs"],
        }

    log_slice = srv.parse_log_since(log_off)
    win = srv.mon.window_summary()
    u = st["usage"]
    prompt_tok = int(u.get("prompt_tokens") or est_tok)
    content = st["content"]
    gen_tok = int(u.get("completion_tokens") or tok.count(content))
    first_line = content.strip().splitlines()[0].strip() if content.strip() else ""
    exact_line1 = code in first_line
    recalled = exact_line1 or (code in content[:200])
    ttft = st["ttft_s"] or 0.0
    dec_s = st["decode_s"] or 0.0
    wall_prefill_tps = round(prompt_tok / max(ttft, 1e-6), 1) if ttft > 0 else None
    client_decode_tps = round(max(gen_tok - 1, 1) / max(dec_s, 1e-6), 1) if dec_s > 0 and gen_tok > 1 else None
    draft = extract_draft_stats(u, log_slice)

    return {
        "target_tokens": target_tokens,
        "est_prompt_tokens": est_tok,
        "prompt_tokens": prompt_tok,
        "gen_tokens": gen_tok,
        "prefill_s": ttft,
        "wall_prefill_tps": wall_prefill_tps,
        "server_prefill_tps": u.get("prompt_tokens_per_sec"),
        "decode_s": dec_s,
        "client_decode_tps": client_decode_tps,
        "server_decode_tps": u.get("completion_tokens_per_sec"),
        "wall_s": st["wall_s"],
        "expected_code": code,
        "first_line": first_line[:80],
        "exact_line1": exact_line1,
        "recall": recalled,
        "finish_reason": st["finish_reason"],
        "content": content,
        "failed_allocs": log_slice["failed_allocs"],
        "resources": win,
        **draft,
    }


def _strip_content(obj: Any) -> Any:
    """Return a deep-ish copy with raw long 'content' strings removed for clean JSON artifacts."""
    if isinstance(obj, dict):
        return {k: _strip_content(v) for k, v in obj.items() if k != "content"}
    if isinstance(obj, list):
        return [_strip_content(x) for x in obj]
    return obj


def compare_token_sequences(ids_a: list[int], ids_b: list[int], text_a: str, text_b: str) -> dict[str, Any]:
    min_len = min(len(ids_a), len(ids_b))
    common = next((i for i in range(min_len) if ids_a[i] != ids_b[i]), min_len)
    identical = ids_a == ids_b
    res: dict[str, Any] = {
        "identical": identical,
        "len_tuning0": len(ids_a),
        "len_tuning1": len(ids_b),
        "common_prefix_tokens": common,
    }
    if not identical:
        res["first_diff_ids"] = [
            ids_a[common] if common < len(ids_a) else None,
            ids_b[common] if common < len(ids_b) else None,
        ]
        # Locate first character diff in decoded text for human inspection
        c_min = min(len(text_a), len(text_b))
        c_pos = next((i for i in range(c_min) if text_a[i] != text_b[i]), c_min)
        res["text_diff_preview"] = {
            "char_offset": c_pos,
            "tuning0": text_a[max(0, c_pos - 40) : c_pos + 80],
            "tuning1": text_b[max(0, c_pos - 40) : c_pos + 80],
        }
    return res


# ---------------------------------------------------------------------------
# Phase implementations
# ---------------------------------------------------------------------------


def make_session(args: argparse.Namespace, run_dir: Path, label: str, **overrides: Any) -> ServerSession:
    kw: dict[str, Any] = dict(
        label=label,
        run_dir=run_dir,
        port=args.port,
        exl3_tree=Path(args.exl3_tree),
        tabby_tree=Path(args.tabby_tree),
        launcher=Path(args.launcher),
        venv=Path(args.venv),
        deps_dir=Path(args.deps_dir),
        models_dir=Path(args.models_dir),
        model_name=args.model_name,
        base_config=Path(args.base_config) if args.base_config else None,
        split=args.split,
        draft=args.draft,
        draft_model_name=args.draft_name,
        ngram_ram=args.ngram_ram,
        ctx_k=args.ctx_k,
        batch_size=args.batch_size,
        tuning=args.tuning,
        ballast_mib=0,
        direct=args.direct,
        ready_timeout_s=args.ready_timeout,
    )
    kw.update(overrides)
    return ServerSession(**kw)


def phase_core(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    print("\n================ PHASE: core ================", flush=True)
    with make_session(args, run_dir, "core") as srv:
        if not srv.start():
            return {"phase": "core", "pass": False, "server": srv.load_telemetry()}
        warmup_server(srv.base_url, srv.model_name)

        # 1. Six sequential greedy coding prompts (matching Inkling's conc.py seq 6 TEMP=0)
        print("[core] Running 6 sequential greedy coding prompts (temp=0, 1000 max_tokens)...", flush=True)
        seq6 = run_coding_batch(srv, 6, concurrent_run=False, max_tokens=1000, temperature=0.0)
        print(
            f"[core] seq6: mean_srv={seq6['mean_server_tps']} tok/s | wall={seq6['aggregate_wall_tps']} tok/s "
            f"| draft={seq6['draft_accept_pct_log']}% | peak_vram={seq6['resources']['vram_peak_mib']:.0f} MiB",
            flush=True,
        )

        # 2. Concurrent greedy coding prompts (2, 3, 4 slots)
        conc_results: dict[str, Any] = {}
        for n in (2, 3, 4):
            if n > args.batch_size:
                continue
            print(f"[core] Running {n}x concurrent greedy coding prompts (temp=0, 1000 max_tokens)...", flush=True)
            c_res = run_coding_batch(srv, n, concurrent_run=True, max_tokens=1000, temperature=0.0)
            conc_results[f"conc_{n}"] = _strip_content(c_res)
            per_slot = [s.get("server_decode_tps") for s in c_res["slots"]]
            print(
                f"[core] conc_{n}: agg={c_res['aggregate_wall_tps']} tok/s (wall={c_res['wall_s']}s) "
                f"| per_slot={per_slot} | draft={c_res['draft_accept_pct_log']}% "
                f"| peak_vram={c_res['resources']['vram_peak_mib']:.0f} MiB",
                flush=True,
            )

        # 3. Sampled prose prompts (temp=0.7 & temp=0.8)
        prose_results: dict[str, Any] = {}
        for pname, prompt, sampling, max_tok in PROSE_PROMPTS:
            log_off = srv.log_offset()
            srv.mon.reset_window()
            resp, wall_s = chat_nonstream(
                srv.base_url,
                srv.model_name,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tok,
                extra={**sampling, "reasoning_effort": "off"},
            )
            log_slice = srv.parse_log_since(log_off)
            win = srv.mon.window_summary()
            u = resp.get("usage") or {}
            comp_tok = int(u.get("completion_tokens") or 0)
            draft = extract_draft_stats(u, log_slice)
            rec = {
                "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": comp_tok,
                "server_decode_tps": u.get("completion_tokens_per_sec"),
                "wall_s": round(wall_s, 2),
                "wall_tps": round(comp_tok / max(wall_s, 1e-6), 1),
                "sampling": sampling,
                "finish_reason": resp["choices"][0].get("finish_reason"),
                "failed_allocs": log_slice["failed_allocs"],
                "resources": win,
                **draft,
            }
            prose_results[pname] = rec
            print(
                f"[core] {pname}: srv={rec['server_decode_tps']} tok/s | wall={rec['wall_tps']} tok/s "
                f"| n={comp_tok} | draft={rec['draft_accept_pct']}%",
                flush=True,
            )

        server_tel = srv.load_telemetry()
        ok = seq6["pass"] and all(v["pass"] for v in conc_results.values())
        return {
            "phase": "core",
            "pass": ok,
            "server": server_tel,
            "seq_6_greedy": _strip_content(seq6),
            "concurrent_greedy": conc_results,
            "sampled_prose": prose_results,
        }


def phase_tuning_ab(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    print("\n================ PHASE: tuning-ab ================", flush=True)
    model_dir = Path(args.models_dir) / args.model_name
    runs: dict[str, Any] = {}
    raw_texts: dict[str, dict[str, Any]] = {}

    for tuning_val in (0, 1):
        key = f"tuning_{tuning_val}"
        with make_session(args, run_dir, f"tuning_ab_{tuning_val}", tuning=tuning_val) as srv:
            if not srv.start():
                runs[key] = {"pass": False, "server": srv.load_telemetry()}
                continue
            warmup_server(srv.base_url, srv.model_name)
            tok = LocalTokenizer(model_dir, srv.base_url)

            print(f"[tuning-ab] ({key}) Single greedy code (2 prompts, 600 tok)...", flush=True)
            single = run_coding_batch(srv, 2, concurrent_run=False, max_tokens=600, temperature=0.0)

            print(f"[tuning-ab] ({key}) 4x concurrent greedy code (600 tok)...", flush=True)
            conc4 = run_coding_batch(srv, min(4, args.batch_size), concurrent_run=True, max_tokens=600, temperature=0.0)

            print(f"[tuning-ab] ({key}) 32k prefill + greedy decode (fixed seed)...", flush=True)
            ctx32 = run_longctx_needle(
                srv, tok, 32 * 1024, seed=20261204, max_tokens=400, needle_fraction=0.5, decode_code_after=True
            )

            raw_texts[key] = {
                "single": [
                    (s.get("content", ""), tok.encode_ids(s.get("content", "")))
                    for s in single["slots"]
                ],
                "ctx32": (ctx32.get("content", ""), tok.encode_ids(ctx32.get("content", ""))),
            }

            runs[key] = {
                "pass": single["pass"] and conc4["pass"] and bool(ctx32.get("recall")),
                "server": srv.load_telemetry(),
                "single_greedy": _strip_content(single),
                "conc4_greedy": _strip_content(conc4),
                "ctx_32k": _strip_content(ctx32),
            }
            print(
                f"[tuning-ab] ({key}) single={single['mean_server_tps']} tok/s | "
                f"conc4_agg={conc4['aggregate_wall_tps']} tok/s | "
                f"32k prefill={ctx32.get('server_prefill_tps') or ctx32.get('wall_prefill_tps')} tok/s "
                f"decode={ctx32.get('server_decode_tps') or ctx32.get('client_decode_tps')} tok/s "
                f"recall={ctx32.get('recall')}",
                flush=True,
            )
        time.sleep(2.0)

    comparison: dict[str, Any] = {}
    if "tuning_0" in raw_texts and "tuning_1" in raw_texts:
        r0, r1 = runs["tuning_0"], runs["tuning_1"]

        def _ratio(a: float | None, b: float | None) -> float | None:
            if a and b and a > 0:
                return round(b / a, 4)
            return None

        comparison["speedup_tuning1_over_tuning0"] = {
            "single_mean_server_tps": _ratio(r0["single_greedy"]["mean_server_tps"], r1["single_greedy"]["mean_server_tps"]),
            "conc4_aggregate_wall_tps": _ratio(r0["conc4_greedy"]["aggregate_wall_tps"], r1["conc4_greedy"]["aggregate_wall_tps"]),
            "ctx32_prefill_tps": _ratio(
                r0["ctx_32k"].get("server_prefill_tps") or r0["ctx_32k"].get("wall_prefill_tps"),
                r1["ctx_32k"].get("server_prefill_tps") or r1["ctx_32k"].get("wall_prefill_tps"),
            ),
            "ctx32_decode_tps": _ratio(
                r0["ctx_32k"].get("server_decode_tps") or r0["ctx_32k"].get("client_decode_tps"),
                r1["ctx_32k"].get("server_decode_tps") or r1["ctx_32k"].get("client_decode_tps"),
            ),
        }

        single_cmp = []
        for idx, ((ta, ia), (tb, ib)) in enumerate(zip(raw_texts["tuning_0"]["single"], raw_texts["tuning_1"]["single"])):
            c = compare_token_sequences(ia, ib, ta, tb)
            c["prompt_index"] = idx
            single_cmp.append(c)
        ta32, ia32 = raw_texts["tuning_0"]["ctx32"]
        tb32, ib32 = raw_texts["tuning_1"]["ctx32"]
        ctx32_cmp = compare_token_sequences(ia32, ib32, ta32, tb32)

        comparison["greedy_identity"] = {
            "single_prompts": single_cmp,
            "ctx_32k": ctx32_cmp,
            "all_identical": all(x["identical"] for x in single_cmp) and ctx32_cmp["identical"],
        }
        print("[tuning-ab] Speedup (tuning1 / tuning0):", json.dumps(comparison["speedup_tuning1_over_tuning0"]), flush=True)
        print("[tuning-ab] Greedy token identity:", json.dumps(comparison["greedy_identity"]), flush=True)

    return {
        "phase": "tuning-ab",
        "pass": all(r.get("pass") for r in runs.values()) and len(runs) == 2,
        "runs": runs,
        "comparison": comparison,
    }


def _parse_conc_needle_spec(spec: str) -> tuple[int, int]:
    """Parse '2x100' or '2x100k' -> (2, 100)."""
    m = re.fullmatch(r"(\d+)x(\d+)[kK]?", spec.strip())
    if not m:
        raise ValueError(f"Invalid concurrent needle spec {spec!r}; expected e.g. '2x100k' or '3x70k'")
    return int(m.group(1)), int(m.group(2))


def phase_longctx(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    print("\n================ PHASE: longctx ================", flush=True)
    model_dir = Path(args.models_dir) / args.model_name
    with make_session(args, run_dir, "longctx") as srv:
        if not srv.start():
            return {"phase": "longctx", "pass": False, "server": srv.load_telemetry()}
        warmup_server(srv.base_url, srv.model_name)
        tok = LocalTokenizer(model_dir, srv.base_url)

        # 1. Single-request depth sweep (32k, 128k, 240k+)
        depth_results: list[dict[str, Any]] = []
        base_seed = int(time.time())
        for idx, dk in enumerate(args.longctx_depths):
            target = int(dk * 1024)
            print(f"[longctx] Single depth ~{dk}k ({target} tok) diverse needle + decode...", flush=True)
            res = run_longctx_needle(
                srv,
                tok,
                target,
                seed=base_seed + idx * 101 + dk * 17,
                max_tokens=400,
                needle_fraction=0.5,
                decode_code_after=True,
            )
            depth_results.append(_strip_content(res))
            print(
                f"[longctx] {dk}k: prompt={res.get('prompt_tokens')} "
                f"prefill={res.get('server_prefill_tps') or res.get('wall_prefill_tps')} tok/s ({res.get('prefill_s')}s) "
                f"decode={res.get('server_decode_tps') or res.get('client_decode_tps')} tok/s "
                f"recall={res.get('recall')} peak_vram={res['resources']['vram_peak_mib']:.0f} MiB "
                f"alloc_retries={res.get('failed_allocs')}",
                flush=True,
            )

        # 2. Concurrent multi-needle sharing 256k cache (e.g. 2x100k, 3x70k)
        conc_needles_out: list[dict[str, Any]] = []
        for s_idx, spec in enumerate(args.conc_needles):
            n_slots, depth_k = _parse_conc_needle_spec(spec)
            print(f"[longctx] Concurrent multi-needle {n_slots}x{depth_k}k (~{n_slots * depth_k}k shared KV)...", flush=True)

            # Pre-generate prompts on CPU before starting threads so all requests arrive together
            prepared: list[tuple[int, str, str, int]] = []
            for slot_i in range(n_slots):
                frac = 0.25 + 0.5 * (slot_i / max(n_slots - 1, 1))
                text, code, est = build_diverse_needle_prompt(
                    depth_k * 1024,
                    tok,
                    seed=base_seed + 50000 + s_idx * 1000 + slot_i * 73,
                    needle_fraction=frac,
                    decode_code_after=False,
                )
                prepared.append((slot_i, text, code, est))

            all_codes = {slot_i: code for slot_i, _, code, _ in prepared}
            log_off = srv.log_offset()
            srv.mon.reset_window()
            t0 = time.monotonic()

            def _needle_worker(item: tuple[int, str, str, int]) -> dict[str, Any]:
                slot_i, text, code, est = item
                try:
                    resp, dt = chat_nonstream(
                        srv.base_url,
                        srv.model_name,
                        [{"role": "user", "content": text}],
                        max_tokens=128,
                        extra={"temperature": 0, "reasoning_effort": "off"},
                        timeout=3600,
                    )
                    u = resp.get("usage") or {}
                    ans = (resp["choices"][0]["message"].get("content") or "").strip()
                    other_codes = [c for k, c in all_codes.items() if k != slot_i]
                    leaked = [c for c in other_codes if c in ans]
                    return {
                        "slot": slot_i,
                        "prompt_tokens": u.get("prompt_tokens") or est,
                        "completion_tokens": u.get("completion_tokens"),
                        "server_prefill_tps": u.get("prompt_tokens_per_sec"),
                        "server_decode_tps": u.get("completion_tokens_per_sec"),
                        "wall_s": round(dt, 2),
                        "expected_code": code,
                        "answer": ans[:80],
                        "recall": (code in ans) and not leaked,
                        "cross_contamination": leaked,
                    }
                except Exception as e:
                    return {"slot": slot_i, "expected_code": code, "error": repr(e)[:300], "recall": False}

            with concurrent.futures.ThreadPoolExecutor(max_workers=n_slots) as ex:
                slot_res = sorted(ex.map(_needle_worker, prepared), key=lambda r: r["slot"])
            wall = round(time.monotonic() - t0, 2)
            log_slice = srv.parse_log_since(log_off)
            win = srv.mon.window_summary()
            rec = {
                "spec": f"{n_slots}x{depth_k}k",
                "n_slots": n_slots,
                "depth_k": depth_k,
                "total_prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in slot_res),
                "wall_s": wall,
                "all_recalled": all(r.get("recall") for r in slot_res),
                "failed_allocs": log_slice["failed_allocs"],
                "resources": win,
                "slots": slot_res,
            }
            conc_needles_out.append(rec)
            print(
                f"[longctx] {rec['spec']}: total_prompt={rec['total_prompt_tokens']} wall={wall}s "
                f"all_recalled={rec['all_recalled']} peak_vram={win['vram_peak_mib']:.0f} MiB "
                f"alloc_retries={log_slice['failed_allocs']}",
                flush=True,
            )

        ok = all(r.get("recall") for r in depth_results) and all(r.get("all_recalled") for r in conc_needles_out)
        return {
            "phase": "longctx",
            "pass": ok,
            "server": srv.load_telemetry(),
            "single_depths": depth_results,
            "concurrent_needles": conc_needles_out,
        }


def phase_matrix(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    print("\n================ PHASE: matrix ================", flush=True)
    model_dir = Path(args.models_dir) / args.model_name

    # Build matrix cells: (split, ballast_mib, draft, ngram_ram, tag)
    cells: list[dict[str, Any]] = []
    for sp in args.matrix_splits:
        for bm in args.matrix_ballasts:
            cells.append({
                "tag": f"split{sp}_ballast{bm}_{args.draft}_ssd",
                "split": sp,
                "ballast_mib": bm,
                "draft": args.draft,
                "ngram_ram": False,
            })
    if not args.no_matrix_ablations:
        base_split = args.matrix_splits[0] if args.matrix_splits else 96
        for d in DRAFT_MODES:
            # The other draft modes at the base split, so the default's VRAM and speed have their fallbacks beside them
            if d in (args.draft, "none"):
                continue
            cells.append({
                "tag": f"split{base_split}_ballast0_{d}_ssd",
                "split": base_split,
                "ballast_mib": 0,
                "draft": d,
                "ngram_ram": False,
            })
        if args.draft != "none":
            cells.append({
                "tag": f"split{base_split}_ballast0_nodraft_ssd",
                "split": base_split,
                "ballast_mib": 0,
                "draft": "none",
                "ngram_ram": False,
            })
        cells.append({
            "tag": f"split{base_split}_ballast0_{args.draft}_ngramram",
            "split": base_split,
            "ballast_mib": 0,
            "draft": args.draft,
            "ngram_ram": True,
        })

    rows: list[dict[str, Any]] = []
    for cell in cells:
        tag = cell["tag"]
        print(f"\n[matrix] --- Cell: {tag} ---", flush=True)
        with make_session(
            args,
            run_dir,
            f"matrix_{tag}",
            split=cell["split"],
            draft=cell["draft"],
            ngram_ram=cell["ngram_ram"],
            ballast_mib=cell["ballast_mib"],
        ) as srv:
            loaded = srv.start()
            row: dict[str, Any] = {**cell, "loaded": loaded}
            if loaded:
                warmup_server(srv.base_url, srv.model_name)
                tok = LocalTokenizer(model_dir, srv.base_url)

                single = run_coding_batch(srv, 1, concurrent_run=False, max_tokens=600, temperature=0.0)
                conc4 = run_coding_batch(srv, min(4, args.batch_size), concurrent_run=True, max_tokens=600, temperature=0.0)
                needle32 = run_longctx_needle(
                    srv, tok, 32 * 1024, seed=int(time.time()) + cell["split"], max_tokens=200, decode_code_after=False
                )
                row["single_greedy"] = _strip_content(single)
                row["conc4_greedy"] = _strip_content(conc4)
                row["needle_32k"] = _strip_content(needle32)
                row["pass"] = single["pass"] and conc4["pass"] and bool(needle32.get("recall"))
            else:
                row["pass"] = False
            row["server"] = srv.load_telemetry()
            rows.append(row)
        time.sleep(2.0)

    # Print crisp Markdown summary table
    print("\n[matrix] Summary Table:", flush=True)
    print(
        "| Cell | Loaded | Load VRAM (fdinfo) | Peak VRAM (sysfs) | RSS Peak | MemAvail Δ | Single tok/s | 4x Agg tok/s | 32k Needle | OOMs |",
        flush=True,
    )
    print("|---|---|---|---|---|---|---|---|---|---|", flush=True)
    for r in rows:
        sv = r["server"]
        if r["loaded"]:
            s_tps = r["single_greedy"].get("mean_server_tps")
            c4_tps = r["conc4_greedy"].get("aggregate_wall_tps")
            n_ok = "PASS" if r["needle_32k"].get("recall") else "FAIL"
            print(
                f"| {r['tag']} | YES | {sv['proc_vram_after_load_mib']:.0f} MiB | "
                f"{sv['vram_peak_mib']:.0f} MiB | {sv['rss_peak_mib']:.0f} MiB | "
                f"{sv['mem_avail_delta_gb']:.2f} GB | {s_tps} | {c4_tps} | {n_ok} | {sv['pytorch_failed_allocs']} |",
                flush=True,
            )
        else:
            print(
                f"| {r['tag']} | NO ({sv['load_error']}) | — | {sv['vram_peak_mib']:.0f} MiB | — | — | — | — | — | {sv['pytorch_failed_allocs']} |",
                flush=True,
            )

    return {
        "phase": "matrix",
        "pass": any(r["loaded"] and r["pass"] for r in rows),
        "rows": rows,
    }


def phase_features(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    print("\n================ PHASE: features ================", flush=True)
    with make_session(args, run_dir, "features") as srv:
        if not srv.start():
            return {"phase": "features", "pass": False, "server": srv.load_telemetry()}
        warmup_server(srv.base_url, srv.model_name)

        # ---- 1. Vision verification (640x360 & 1920x1080 generated PNG cards) ----
        print("[features] 1/3 Vision verification (640x360 & 1920x1080 generated dark-mode PNG cards)...", flush=True)
        vision_results: list[dict[str, Any]] = []
        rng = random.SystemRandom()
        for w, h in ((640, 360), (1920, 1080)):
            code = str(rng.randint(1000, 9999))
            png_bytes = generate_vision_test_card(w, h, code)
            card_path = run_dir / f"test_card_{w}x{h}.png"
            card_path.write_bytes(png_bytes)
            b64 = base64.b64encode(png_bytes).decode("ascii")

            srv.mon.reset_window()
            try:
                resp, dt = chat_nonstream(
                    srv.base_url,
                    srv.model_name,
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                                {
                                    "type": "text",
                                    "text": (
                                        "What 4-digit number is written in this image, and what two coloured shapes "
                                        "are shown? Answer in one short sentence."
                                    ),
                                },
                            ],
                        }
                    ],
                    max_tokens=256,
                    extra={"temperature": 0, "reasoning_effort": "off"},
                    timeout=300,
                )
                ans = (resp["choices"][0]["message"].get("content") or "").strip()
                u = resp.get("usage") or {}
                ocr_ok = bool(re.search(rf"(?<!\d){re.escape(code)}(?!\d)", ans))
                pairs = vision_colour_shape_pairs(ans)
                shapes_ok = pairs == {("red", "circle"), ("blue", "square")}
                win = srv.mon.window_summary()
                rec = {
                    "resolution": f"{w}x{h}",
                    "image_path": str(card_path),
                    "expected_code": code,
                    "answer": ans,
                    "ocr_pass": ocr_ok,
                    "detected_pairs": sorted(list(pairs)),
                    "shapes_pass": shapes_ok,
                    "pass": ocr_ok and shapes_ok,
                    "prompt_tokens": u.get("prompt_tokens"),
                    "seconds": round(dt, 2),
                    "resources": win,
                }
            except Exception as e:
                rec = {
                    "resolution": f"{w}x{h}",
                    "image_path": str(card_path),
                    "expected_code": code,
                    "error": repr(e)[:300],
                    "pass": False,
                    "resources": srv.mon.window_summary(),
                }
            vision_results.append(rec)
            print(
                f"[features] vision {w}x{h}: pass={rec['pass']} code={code} "
                f"ocr={rec.get('ocr_pass')} shapes={rec.get('shapes_pass')} "
                f"mem_delta={rec['resources']['mem_avail_delta_mib']:.0f} MiB ans={rec.get('answer', '')[:90]!r}",
                flush=True,
            )

        # ---- 2. Tool calling (qwen3_coder: non-streamed + streamed SSE + multi-turn) ----
        print("[features] 2/3 Tool calling verification (qwen3_coder non-streamed, streamed SSE, multi-turn)...", flush=True)
        tools_spec = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate_sum",
                    "description": "Return the sum of two integers.",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                        "required": ["a", "b"],
                    },
                },
            },
        ]
        tool_prompt = [{"role": "user", "content": "Call get_weather to check the current weather in Tokyo in celsius."}]

        def _validate_tool_call(tc_list: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
            if not tc_list:
                return False, {"reason": "no tool_calls returned"}
            fn = tc_list[0].get("function") or {}
            name = fn.get("name")
            raw_args = fn.get("arguments")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception as exc:
                return False, {"reason": f"invalid JSON args: {exc}", "raw_args": raw_args}
            ok_call = (
                name == "get_weather"
                and isinstance(parsed, dict)
                and "tokyo" in str(parsed.get("city", "")).lower()
            )
            return ok_call, {"name": name, "arguments": parsed}

        # Non-streamed
        tool_nonstream: dict[str, Any]
        try:
            r_ns, dt_ns = chat_nonstream(
                srv.base_url,
                srv.model_name,
                tool_prompt,
                max_tokens=256,
                extra={"tools": tools_spec, "temperature": 0, "reasoning_effort": "off"},
                timeout=180,
            )
            msg_ns = r_ns["choices"][0]["message"]
            tcs_ns = msg_ns.get("tool_calls") or []
            ok_ns, detail_ns = _validate_tool_call(tcs_ns)
            role_ok_ns = msg_ns.get("role") == "assistant"
            tool_nonstream = {
                "pass": ok_ns and role_ok_ns,
                "role": msg_ns.get("role"),
                "finish_reason": r_ns["choices"][0].get("finish_reason"),
                "tool_calls": tcs_ns,
                "validation": detail_ns,
                "seconds": round(dt_ns, 2),
            }
        except Exception as e:
            tool_nonstream = {"pass": False, "error": repr(e)[:300]}

        # Streamed SSE
        tool_stream: dict[str, Any]
        try:
            st_tc = chat_stream(
                srv.base_url,
                srv.model_name,
                tool_prompt,
                max_tokens=256,
                extra={"tools": tools_spec, "temperature": 0, "reasoning_effort": "off"},
                timeout=180,
            )
            ok_st, detail_st = _validate_tool_call(st_tc["tool_calls"])
            has_role_assistant = "assistant" in st_tc["roles_seen"]
            tool_stream = {
                "pass": ok_st and has_role_assistant,
                "roles_seen": st_tc["roles_seen"],
                "has_role_assistant": has_role_assistant,
                "finish_reason": st_tc["finish_reason"],
                "tool_calls": st_tc["tool_calls"],
                "validation": detail_st,
                "wall_s": st_tc["wall_s"],
            }
        except Exception as e:
            tool_stream = {"pass": False, "error": repr(e)[:300]}

        # Multi-turn tool response follow-up
        tool_multiturn: dict[str, Any]
        if tool_nonstream.get("pass"):
            try:
                first_tc = tool_nonstream["tool_calls"][0]
                tc_id = first_tc.get("id") or "call_weather_1"
                # OpenAI chat schema requires tool_calls[].function.arguments to be a JSON string;
                # TabbyAPI deserializes it to a dict before rendering the Jinja template.
                fn_args = first_tc["function"]["arguments"]
                if not isinstance(fn_args, str):
                    fn_args = json.dumps(fn_args)
                mt_msgs = [
                    tool_prompt[0],
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {"name": first_tc["function"]["name"], "arguments": fn_args},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": tc_id, "content": '{"city": "Tokyo", "temp_c": 19, "condition": "clear"}'},
                ]
                r_mt, dt_mt = chat_nonstream(
                    srv.base_url,
                    srv.model_name,
                    mt_msgs,
                    max_tokens=128,
                    extra={"tools": tools_spec, "temperature": 0, "reasoning_effort": "off"},
                    timeout=180,
                )
                ans_mt = (r_mt["choices"][0]["message"].get("content") or "").strip()
                tool_multiturn = {
                    "pass": ("19" in ans_mt) and ("tokyo" in ans_mt.lower()),
                    "answer": ans_mt[:160],
                    "seconds": round(dt_mt, 2),
                }
            except Exception as e:
                tool_multiturn = {"pass": False, "error": repr(e)[:300]}
        else:
            tool_multiturn = {"pass": False, "skipped": "non-streamed tool call failed"}

        print(
            f"[features] tool_calls: nonstream={tool_nonstream['pass']} "
            f"stream_sse={tool_stream['pass']} (role_assistant={tool_stream.get('has_role_assistant')}) "
            f"multiturn={tool_multiturn['pass']}",
            flush=True,
        )

        # ---- 3. qwen4-effort-aliases verification (all 8 aliases) ----
        print("[features] 3/3 qwen4-effort-aliases verification (all 8 aliases)...", flush=True)
        effort_results: list[dict[str, Any]] = []
        for alias, mapped, expect_reasoning in EFFORT_ALIASES:
            try:
                resp, dt = chat_nonstream(
                    srv.base_url,
                    srv.model_name,
                    [{"role": "user", "content": "What is (17 * 23) + 19? Reply with the final integer."}],
                    max_tokens=512,
                    extra={"temperature": 0, "reasoning_effort": alias},
                    timeout=180,
                )
                msg = resp["choices"][0]["message"]
                u = resp.get("usage") or {}
                rea = msg.get("reasoning_content") or msg.get("reasoning") or ""
                cnt = (msg.get("content") or "").strip()
                if not expect_reasoning:
                    # off / none: must have NO reasoning_content and non-empty content
                    alias_ok = (len(rea.strip()) == 0) and (len(cnt) > 0)
                else:
                    # low / minimal / medium / high / xhigh / max: HTTP 200, no Jinja error, non-empty reasoning or content
                    alias_ok = (len(rea.strip()) > 0) or (len(cnt) > 0)
                rec = {
                    "alias": alias,
                    "mapped_effort": mapped,
                    "expect_reasoning": expect_reasoning,
                    "http_status": 200,
                    "reasoning_len": len(rea),
                    "content_len": len(cnt),
                    "content_preview": cnt[:80],
                    "completion_tokens": u.get("completion_tokens"),
                    "finish_reason": resp["choices"][0].get("finish_reason"),
                    "seconds": round(dt, 2),
                    "pass": alias_ok,
                }
            except urllib.error.HTTPError as he:
                err_body = he.read().decode("utf-8", errors="replace")[:300]
                rec = {
                    "alias": alias,
                    "mapped_effort": mapped,
                    "expect_reasoning": expect_reasoning,
                    "http_status": he.code,
                    "error": err_body,
                    "pass": False,
                }
            except Exception as e:
                rec = {
                    "alias": alias,
                    "mapped_effort": mapped,
                    "expect_reasoning": expect_reasoning,
                    "error": repr(e)[:300],
                    "pass": False,
                }
            effort_results.append(rec)
            print(
                f"[features] effort={alias:7s} (-> {mapped:5s}): pass={rec['pass']} "
                f"http={rec.get('http_status')} rea_len={rec.get('reasoning_len')} "
                f"content={rec.get('content_preview', '')!r}",
                flush=True,
            )

        vision_ok = all(r["pass"] for r in vision_results)
        tools_ok = tool_nonstream["pass"] and tool_stream["pass"] and tool_multiturn["pass"]
        efforts_ok = all(r["pass"] for r in effort_results)
        return {
            "phase": "features",
            "pass": vision_ok and tools_ok and efforts_ok,
            "server": srv.load_telemetry(),
            "vision": {"pass": vision_ok, "cards": vision_results},
            "tool_calling": {
                "pass": tools_ok,
                "non_streamed": tool_nonstream,
                "streamed_sse": tool_stream,
                "multi_turn": tool_multiturn,
            },
            "effort_aliases": {"pass": efforts_ok, "results": effort_results},
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _default_base_config() -> str | None:
    for p in DEFAULT_BASE_CONFIG_CANDIDATES:
        if p.is_file():
            return str(p)
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--phase",
        nargs="+",
        choices=["core", "tuning-ab", "longctx", "matrix", "features", "all"],
        help="Phase(s) to execute (required unless internal ballast mode).",
    )
    ap.add_argument("--tag", default="qwen4", help="Run tag prefix for results directory (default: qwen4).")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help=f"Results root directory (default: {DEFAULT_OUT_DIR}).")
    ap.add_argument("--port", type=int, default=18082, help="Local TabbyAPI port (default: 18082; never 8096).")
    ap.add_argument("--allow-port-8096", action="store_true", help="Allow binding port 8096 (disabled by safety guard by default).")

    # Paths
    ap.add_argument("--exl3-tree", default=str(DEFAULT_EXL3_TREE), help=f"ExLlamaV3 worktree (default: {DEFAULT_EXL3_TREE}).")
    ap.add_argument("--tabby-tree", default=str(DEFAULT_TABBY_TREE), help=f"TabbyAPI worktree (default: {DEFAULT_TABBY_TREE}).")
    ap.add_argument("--launcher", default=str(DEFAULT_LAUNCHER), help=f"Recipe launcher script (default: {DEFAULT_LAUNCHER}).")
    ap.add_argument("--direct", action="store_true", help="Always launch python main.py directly instead of --launcher.")
    ap.add_argument("--base-config", default=_default_base_config(), help="Base Qwen4 YAML config to merge overrides over.")
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help=f"Models directory (default: {DEFAULT_MODELS_DIR}).")
    ap.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help=f"Model folder name (default: {DEFAULT_MODEL_NAME}).")
    ap.add_argument("--venv", default=str(DEFAULT_VENV), help=f"ROCm Python venv (default: {DEFAULT_VENV}).")
    ap.add_argument("--deps-dir", default=str(DEFAULT_DEPS_DIR), help=f"Triton/Python headers deps dir (default: {DEFAULT_DEPS_DIR}).")

    # Model / serving defaults for core, longctx, features
    ap.add_argument("--split", type=int, default=128, help="Default cpu_moe_split_experts (default: 128).")
    ap.add_argument(
        "--draft",
        choices=list(DRAFT_MODES),
        default="dflash2",
        help="Default draft mode: dflash2 (RadixArk DFlash2 drafter, 7 tokens, draft_max_rows 16), "
        "mtp (built-in MTP head, 2 tokens) or none (default: dflash2).",
    )
    ap.add_argument(
        "--draft-name",
        default=DEFAULT_DRAFT_NAME,
        help=f"DFlash2 drafter folder in --models-dir for --draft dflash2 (default: {DEFAULT_DRAFT_NAME}; "
        "e.g. Qwen4-35B-A3B-DFlash2-EXL3-8.0bpw for a local requant).",
    )
    ap.add_argument("--ngram-ram", action="store_true", help="Set ngram_ram: true for core/longctx/features.")
    ap.add_argument("--ctx-k", type=int, default=256, help="Context cache size in K tokens (default: 256).")
    ap.add_argument("--batch-size", type=int, default=4, help="max_batch_size (default: 4).")
    ap.add_argument("--tuning", type=int, choices=[0, 1], default=1, help="EXL3_TUNING for non-AB phases (default: 1).")
    ap.add_argument("--ready-timeout", type=int, default=300, help="Seconds to wait for TabbyAPI /v1/models (default: 300).")

    # Phase-specific knobs
    ap.add_argument(
        "--longctx-depths",
        type=int,
        nargs="+",
        default=[32, 128, 242],
        help="Single-request longctx depths in K tokens (default: 32 128 242).",
    )
    ap.add_argument(
        "--conc-needles",
        nargs="+",
        default=["2x100k", "3x70k"],
        help="Concurrent multi-needle specs NxDK (default: 2x100k 3x70k).",
    )
    ap.add_argument(
        "--matrix-splits",
        type=int,
        nargs="+",
        default=[96, 128, 160],
        help="cpu_moe_split_experts values for --phase matrix (default: 96 128 160).",
    )
    ap.add_argument(
        "--matrix-ballasts",
        type=int,
        nargs="+",
        default=[0, 1000, 1900],
        help="Ballast VRAM MiB values for --phase matrix (default: 0 1000 1900).",
    )
    ap.add_argument(
        "--no-matrix-ablations",
        action="store_true",
        help="Skip the other DRAFT modes (dflash2 / mtp / none) and NGRAM_RAM=1 ablation rows in --phase matrix.",
    )

    # Hidden internal mode for VRAM ballast subprocess
    ap.add_argument("--_ballast-mib", type=int, default=None, help=argparse.SUPPRESS)

    args = ap.parse_args(argv)
    if args._ballast_mib is None and not args.phase:
        ap.error("--phase is required (choose from: core, tuning-ab, longctx, matrix, features, all)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args._ballast_mib is not None:
        run_ballast_worker(args._ballast_mib)
        return 0

    if args.port == 8096 and not args.allow_port_8096:
        sys.exit("Refusing to bind port 8096 (reserved for live service). Use --port 18082 or --allow-port-8096.")

    phases: list[str] = []
    for p in args.phase:
        if p == "all":
            for sub in ("core", "tuning-ab", "longctx", "matrix", "features"):
                if sub not in phases:
                    phases.append(sub)
        elif p not in phases:
            phases.append(p)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_id = f"{args.tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    dispatch = {
        "core": phase_core,
        "tuning-ab": phase_tuning_ab,
        "longctx": phase_longctx,
        "matrix": phase_matrix,
        "features": phase_features,
    }

    summary: dict[str, Any] = {
        "run_id": run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "exl3_tree": args.exl3_tree,
        "tabby_tree": args.tabby_tree,
        "model_name": args.model_name,
        "port": args.port,
        "phases_requested": phases,
        "results": {},
    }

    all_ok = True
    for ph in phases:
        res = dispatch[ph](args, run_dir)
        summary["results"][ph] = res
        all_ok = all_ok and bool(res.get("pass"))
        (run_dir / f"{ph}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    summary["all_pass"] = all_ok
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    ledger_path = out_root / "ledger.jsonl"
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps({
                "run_id": run_id,
                "finished_at": summary["finished_at"],
                "phases": phases,
                "all_pass": all_ok,
                "summary_path": str(summary_path),
            })
            + "\n"
        )

    print(f"\n=== DONE ({run_id}) all_pass={all_ok} ===", flush=True)
    print(f"Artifacts: {run_dir}", flush=True)
    print(f"Summary:   {summary_path}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
