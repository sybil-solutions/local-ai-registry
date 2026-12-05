#!/bin/bash
# Recipe-kit protocol evidence for the two Qwen4 EXL3 launches, on the clean install (GPU lock held throughout)
W=$(cd "$(dirname "$0")" && pwd); K=$W/../kit; R=$W/../registry; TD=$W/clean/tabbyAPI; E=$W/evidence
exec 9>/tmp/inference-hillclimb.lock; flock 9
cd "$K"
python3 tools/probe.py --models-dir "$TD/models" --out "$E/probe.json" > "$E/probe.log" 2>&1
"$TD/venv/bin/python" -I tools/hw_bw.py cuda > "$E/hw_bw.txt" 2>&1
python3 -I tools/nvme_rand.py "$TD/models/Qwen4-35B-A3B-exl3-3.65bpw/ngram_embedding.safetensors" 4096 131072 > "$E/nvme_rand.json" 2>&1
for spec in "128 exllamav3-rocm-qwen4-35b-a3b-exl3-3.65bpw-mtp2-vision-128k-rx-7900-xtx-24gb 122000" \
            "256 exllamav3-rocm-qwen4-35b-a3b-exl3-3.65bpw-mtp2-kv4-vision-256k-rx-7900-xtx-24gb 244000"; do
  set -- $spec; k=$1; lid=$2; nt=$3; D=$E/${k}k; mkdir -p "$D"
  python3 -c "import json;p=json.load(open('$R/registry/launches/$lid.json'));open('$TD/config.yml','w').write(p['config']['text'])"
  free -g > "$D/free-before.txt"; rocm-smi --showmeminfo vram --showuse --showpower > "$D/rocm-smi-before.txt" 2>&1
  setsid nohup "$W/memwatch-amd.sh" "$D/memwatch.csv" >/dev/null 2>&1 & MW=$!; sleep 5
  ( cd "$TD"; HIP_VISIBLE_DEVICES=0 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True setsid nohup venv/bin/python main.py --config config.yml > "$D/server.log" 2>&1 < /dev/null 9>&- & echo $! > "$D/server.pid" )
  for i in $(seq 300); do timeout 3 curl -s http://127.0.0.1:5000/v1/models >/dev/null && break; sleep 2; done
  timeout 7200 python3 tools/sweep.py --url http://127.0.0.1:5000 --card rx-7900-xtx-24gb --no-early-exit \
    --config "tabbyAPI 5a9afb1 + exllamav3 v1.7.0 56e5298 (gfx1100 source build), $lid, PYTORCH_HIP_ALLOC_CONF=expandable_segments:True" \
    --out "$D/sweep.json" > "$D/sweep.log" 2>&1; echo "sweep rc $?" >> "$D/sweep.log"
  timeout 3600 python3 tools/needle.py --url http://127.0.0.1:5000 --tokens $nt --depth 0.8 --out "$D/needle.json" > "$D/needle.log" 2>&1; echo "needle rc $?" >> "$D/needle.log"
  P=$(cat "$D/server.pid"); kill -TERM $P; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; rm -f "$D/server.pid"
  sleep 5; kill $MW; sleep 2
done
echo KITRUN_DONE > "$E/done"
