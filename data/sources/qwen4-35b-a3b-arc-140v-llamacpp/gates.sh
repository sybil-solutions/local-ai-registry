#!/usr/bin/env bash
# Starts the launch's server exactly as `lab.py render` gives it (port 8000, weights as the SDK downloads them to
# ~/models/Qwen4-35B-A3B-GGUF-85a51187), runs lab.py try --on endpoint under guard.sh, then stops it.
#   gates.sh   (logs: gates.log, gates-server.log; memory: memlog.csv rows named "gates")
cd "$(dirname "$0")"; exec 9>/tmp/inference-hillclimb.lock; flock 9
LAUNCH=llama.cpp-vulkan-qwen4-35b-a3b-ud-iq1-s-mtp-128k-arc-140v
WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c
./guard.sh qwen4 gates & g=$!
cd ../../..
python3 - "$LAUNCH" "$WEIGHTS" <<'EOF'
import os, subprocess, sys
sys.path.insert(0, "lab"); import lab
L = lab.render({"model": "qwen4-35b-a3b", "weights": sys.argv[2], "engine": sys.argv[1], "set": {}, "card": "intel-arc-140v-32gb"})
subprocess.run(["docker", "run", "-d", "--rm", "--name", "qwen4", "--device", "/dev/dri", "-p", "127.0.0.1:8000:8080",
                "--shm-size", L["shm"], "-v", os.path.expanduser(f"~/models/{lab.dirname(sys.argv[2])}") + ":/models:ro",
                "--entrypoint", L["entrypoint"], L["image"], *L["args"]], check=True)
EOF
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 2; docker inspect qwen4 >/dev/null 2>&1 || exit 1; done
python3 lab/lab.py try "$WEIGHTS" --model qwen4-35b-a3b --engine "$LAUNCH" --card intel-arc-140v-32gb \
  --on endpoint --endpoint http://127.0.0.1:8000 \
  --gpu "Intel Arc 140V iGPU (Core Ultra 7 258V, 32 GB LPDDR5X-8533 shared; on AC, balanced)"
echo "TRY_EXIT=$?"
docker logs qwen4 > data/sources/qwen4-35b-a3b-arc-140v-llamacpp/gates-server.log 2>&1
docker stop -t 60 qwen4 >/dev/null 2>&1; wait $g
