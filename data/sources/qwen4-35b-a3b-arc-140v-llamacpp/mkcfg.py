"""Writes configs/NAME.json for the Qwen4 server.  mkcfg.py NAME MODEL_DIR MODEL_FILE [extra llama-server args...]"""
import json, os, sys
name, mdir, mfile, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:625192eab33973e92002f7c3ac45b6b0887d250f18cba1541664802330087ad9"
launch = ["docker", "run", "-d", "--rm", "--name", "qwen4", "--device", "/dev/dri", "-p", "127.0.0.1:8080:8080",
          "-v", f"{os.path.expanduser(mdir)}:/models:ro", IMAGE, "-m", f"/models/{mfile}", "--alias", "qwen4",
          "--host", "0.0.0.0", "--port", "8080", "-c", "32768", "-ngl", "999", "--fit", "off", "--parallel", "1",
          "--cache-ram", "0", "--jinja", "--no-mmproj", "-fa", "on", "-ot", "per_layer_token_embd=CPU",
          "--load-mode", "mmap", "--lazy-mode", "on", *extra]
cfg = {"name": name, "base_url": "http://127.0.0.1:8080", "model": "qwen4", "launch": launch,
       "stop": ["sh", "-c", "docker stop -t 60 qwen4 >/dev/null 2>&1; while docker inspect qwen4 >/dev/null 2>&1; do sleep 1; done"],
       "health_timeout_s": 600, "concurrency": 1, "prefill_lengths": [4096],
       "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, "temperature": 0.7,
       "memory": {"cap_gib": 12, "probe": ["bash", "mem.sh", "qwen4"], "interval_s": 2}, "require_ac": True}
json.dump(cfg, open(f"configs/{name}.json", "w"), indent=1)
