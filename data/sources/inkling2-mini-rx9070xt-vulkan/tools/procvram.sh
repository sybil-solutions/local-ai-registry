#!/bin/bash
# procvram.sh PID: the process's own VRAM in MiB, from amdgpu fdinfo (drm-memory-vram, counted once per DRM client).
for f in /proc/$1/fdinfo/*; do awk '/^drm-client-id:/{c=$2} /^drm-memory-vram:/{v=$2} END{if(c!="")print c, v}' "$f" 2>/dev/null; done |
  sort -u -k1,1 | awk '{s+=$2} END{printf "%d\n", s/1024}'
