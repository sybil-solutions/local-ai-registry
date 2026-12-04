#!/usr/bin/env bash
# Prints the server's pinned footprint in bytes: GPUActive growth over the baseline in gpu_base.kb, plus the container's anon memory.
#   mem.sh C
c=${1:?container}; base=$(cat gpu_base.kb)
gpu=$(awk '/^GPUActive/{print $2}' /proc/meminfo)
cid=$(docker inspect -f '{{.Id}}' "$c" 2>/dev/null) || { echo 0; exit 0; }
anon=$(awk '/^anon /{print $2}' /sys/fs/cgroup/system.slice/docker-"$cid".scope/memory.stat 2>/dev/null || echo 0)
echo $(( (gpu - base) * 1024 + anon ))
