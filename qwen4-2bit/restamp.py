#!/usr/bin/env python3
"""Part 11c: set split.no / split.count of a single-tensor table GGUF in place (so it can stand as shard N of M)."""
import os, struct, sys
sys.path.insert(0, os.path.expanduser("~/p11/src/llama.cpp/gguf-py"))
from gguf import GGUFReader
p, idx, cnt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
r = GGUFReader(p, "r")
offs = {k: (int(r.fields[k].parts[r.fields[k].data[0]].dtype.itemsize), r.fields[k]) for k in ("split.no", "split.count")}
head = open(p, "rb").read(1 << 16)
with open(p, "r+b") as fh:
    for key, val in (("split.no", idx - 1), ("split.count", cnt)):
        kb = key.encode(); pos = head.index(struct.pack("<Q", len(kb)) + kb) + 8 + len(kb)
        vt = struct.unpack_from("<I", head, pos)[0]; fmt = {0: "<B", 2: "<H", 4: "<I"}[vt]
        fh.seek(pos + 4); fh.write(struct.pack(fmt, val))
del r
r = GGUFReader(p, "r"); print(p, [int(r.fields[k].parts[r.fields[k].data[0]][0]) for k in ("split.no", "split.count")])
