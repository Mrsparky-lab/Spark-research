#!/usr/bin/env python3
"""Part 11c: rewrite the n-gram table shard (per_layer_token_embd, rows of 128) from a BF16 table GGUF into another
format, keeping every header KV. Modes:
  q4_0   : plain Q4_0 (4.5 bpw)
  e3     : 3-bit EMULATED inside Q4_0 storage: per block of 32, 8 levels {-4..3}*d (same as a 3.5-bpw Q3 with fp16
           group scale); llama.cpp has no ~3-bit type whose block fits 128-wide rows, so this measures 3-bit QUALITY
           at 4.5-bpw SIZE.
  rtn2   : Q2_0 {-1,0,1,2}*d per 64, RMSE-searched scale (2.25 bpw)
usage: table_q.py SRC_BF16_TABLE_GGUF TEMPLATE_GGUF(any table shard, for KVs) OUT MODE"""
import os, sys, numpy as np
sys.path.insert(0, os.path.expanduser("~/p11/src/llama.cpp/gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType as QT
src, tmpl, out, mode = sys.argv[1:5]
R = GGUFReader(src, "r")
T = [t for t in R.tensors if "per_layer_token_embd" in t.name]; assert len(T) == 1
t = T[0]; ne0, ne1 = int(t.shape[0]), int(t.shape[1]); assert ne0 == 128 and t.tensor_type == QT.BF16
raw = np.asarray(t.data).reshape(-1).view(np.uint16)
qt = {"q4_0": QT.Q4_0, "e3": QT.Q4_0, "rtn2": QT.Q2_0}[mode]
gs = {"q4_0": 32, "e3": 32, "rtn2": 64}[mode]
import struct
hdr = bytearray(open(src, "rb").read(t.data_offset))
nm = t.name.encode(); pos = hdr.index(struct.pack("<Q", len(nm)) + nm) + 8 + len(nm)
nd = struct.unpack_from("<I", hdr, pos)[0]; tpos = pos + 4 + 8 * nd
assert struct.unpack_from("<I", hdr, tpos)[0] == int(QT.BF16)
struct.pack_into("<I", hdr, tpos, int(qt))
assert struct.unpack_from("<Q", hdr, tpos + 4)[0] == 0
fh = open(out, "wb"); fh.write(hdr)
CH = 1 << 26
err_n = err_d = 0.0
for i0 in range(0, raw.size, CH):
    x = (raw[i0:i0 + CH].astype(np.uint32) << 16).view(np.float32).reshape(-1, gs)
    if mode in ("q4_0", "e3"):
        idx = np.abs(x).argmax(1); mx = x[np.arange(len(x)), idx]
        if mode == "q4_0":
            d = (mx / -8).astype(np.float16).astype(np.float32)
            inv = np.where(d != 0, 1 / np.where(d != 0, d, 1), 0)
            q = np.clip(np.floor(x * inv[:, None] + 8.5), 0, 15).astype(np.uint8)
        else:
            d = (mx / -4).astype(np.float16).astype(np.float32)
            inv = np.where(d != 0, 1 / np.where(d != 0, d, 1), 0)
            q = (np.clip(np.floor(x * inv[:, None] + 0.5), -4, 3) + 8).astype(np.uint8)
        deq = (q.astype(np.float32) - 8) * d[:, None]
        qs = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    else:
        amax = np.abs(x).max(1, keepdims=True) + 1e-12
        best = None
        for s in (1.0, -1.0):
            for f in np.linspace(0.25, 0.85, 16):
                d = (s * amax * f).astype(np.float16).astype(np.float32); d[d == 0] = 1e-12
                q = np.clip(np.round(x / d), -1, 2); e = ((x - q * d) ** 2).sum(1, keepdims=True)
                if best is None: best = [e, d]
                else:
                    m = e < best[0]; best[0] = np.where(m, e, best[0]); best[1] = np.where(m, d, best[1])
        d = best[1]; q = (np.clip(np.round(x / d), -1, 2) + 1).astype(np.uint8); d = d[:, 0]
        deq = (q.astype(np.float32) - 1) * d[:, None]
        c = q.reshape(-1, 16, 4); qs = (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).astype(np.uint8)
    err_n += float(((x - deq) ** 2).sum()); err_d += float((x ** 2).sum())
    blk = np.concatenate([d.astype(np.float16).view(np.uint8).reshape(-1, 2), qs], 1)
    fh.write(blk.tobytes())
fh.close()
assert os.path.getsize(out) == t.data_offset + ne0 * ne1 // gs * 18
print(f"{mode} written {out} {os.path.getsize(out)} bytes, relative RMSE {np.sqrt(err_n / err_d):.4f}")
