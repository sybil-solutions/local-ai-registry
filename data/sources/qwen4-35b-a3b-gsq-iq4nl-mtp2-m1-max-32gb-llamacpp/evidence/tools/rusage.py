#!/usr/bin/env python3
"""Per-process I/O and memory counters on macOS via proc_pid_rusage (RUSAGE_INFO_V4), plus the resident size of
the memory-mapped n-gram table from vmmap. No root needed for a process of the same user.

  python3 -I rusage.py PID [NGRAM_SUBSTRING]

Prints one JSON line: pageins (file-backed page faults that read the disk), diskio_bytesread, phys_footprint,
lifetime_max_phys_footprint (GiB), and ngram_resident_mib.
"""
import ctypes, json, re, subprocess, sys

pid = int(sys.argv[1])
needle = sys.argv[2] if len(sys.argv) > 2 else "ngram"
buf = (ctypes.c_uint64 * 64)()  # rusage_info_v4: 16-byte uuid, then uint64 fields
libc = ctypes.CDLL("/usr/lib/libc.dylib")
if libc.proc_pid_rusage(pid, 4, ctypes.byref(buf)) != 0:
    sys.exit("proc_pid_rusage failed")
f = list(buf)[2:]  # skip the uuid (2 x uint64)
out = {"pageins": f[4], "diskio_bytesread": f[16], "phys_footprint_gib": round(f[7] / 2**30, 2),
       "lifetime_max_phys_footprint_gib": round(f[28] / 2**30, 2)}

# vmmap lists each mapped file region with its resident size; sum the ones of the n-gram table.
vm = subprocess.run(["vmmap", "--wide", str(pid)], capture_output=True, text=True).stdout
units = {"K": 1 / 1024, "M": 1, "G": 1024, "B": 1 / 2**20}


def resident_mib(name):
    res = 0.0
    for line in vm.splitlines():
        if name in line and "mapped file" in line:
            m = re.search(r"\[\s*[\d.]+[KMGB]\s+([\d.]+)([KMGB])", line)  # [ virtual resident dirty swapped ]
            if m:
                res += float(m.group(1)) * units[m.group(2)]
    return round(res, 1)


out["ngram_resident_mib"] = resident_mib(needle)
# llama.cpp on Apple Silicon wraps the mmapped model file in Metal buffers, so the weights are clean
# file-backed pages that the footprint does not count; report their resident size separately.
out["model_resident_mib"] = resident_mib("IQ3_XXS-00001")
print(json.dumps(out))
