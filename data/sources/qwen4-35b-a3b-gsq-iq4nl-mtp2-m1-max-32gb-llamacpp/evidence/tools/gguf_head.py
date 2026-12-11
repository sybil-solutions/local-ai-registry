#!/usr/bin/env python3
"""Print the GGUF header of a file: scalar metadata (arrays as their length) and tensor infos.
Reads only the header, so it works on a partial download.
  python3 -I gguf_head.py FILE
"""
import struct, sys

TYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGML = {0: "F32", 1: "F16", 8: "Q8_0", 7: "Q5_1", 20: "IQ4_NL", 18: "IQ3_XXS", 30: "BF16", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}

f = open(sys.argv[1], "rb")


def rd(fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def rstr():
    return f.read(rd("<Q")).decode("utf-8", "replace")


def rval(t):
    if t == 8:
        return rstr()
    if t == 9:
        et, n = rd("<I"), rd("<Q")
        vals = [rval(et) for _ in range(n)]
        return vals if n <= 64 else f"[array of {n}]"
    return rd(TYPES[t])


assert f.read(4) == b"GGUF"
ver, nt, nkv = rd("<I"), rd("<Q"), rd("<Q")
print("version", ver, "tensors", nt, "kv", nkv)
for _ in range(nkv):
    k = rstr()
    print("kv", k, "=", rval(rd("<I")))
for _ in range(nt):
    name = rstr()
    dims = [rd("<Q") for _ in range(rd("<I"))]
    t = rd("<I")
    off = rd("<Q")
    print("tensor", name, dims, GGML.get(t, t), off)
