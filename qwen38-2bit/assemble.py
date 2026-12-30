#!/usr/bin/env python3
"""Part 11: build a GGUF identical to the ISTA Q2_0 file except for the routed-expert tensors,
which are overwritten in place (same type Q2_0, same byte size) with our packed tensors.
usage: assemble.py ISTA_SHARD1 BIN_DIR METHOD OUT_DIR
"""
import os, shutil, sys
sys.path.insert(0, os.path.expanduser("~/p11/src/llama.cpp/gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType as QT

ista1, bindir, method, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)
base = os.path.basename(ista1).replace("GSQ-RCO-Q2_0", f"P11-{method}-Q2_0")
out1 = os.path.join(outdir, base)
out2 = out1.replace("-00001-of-00002", "-00002-of-00002")
ista2 = ista1.replace("-00001-of-00002", "-00002-of-00002")
r = GGUFReader(ista1, "r")
targets = [t for t in r.tensors if t.name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"))]
assert len(targets) == 144, len(targets)
for t in targets:
    assert t.tensor_type == QT.Q2_0, (t.name, t.tensor_type)
    L = int(t.name.split(".")[1]); k = t.name.split(".")[2].split("_")[1]
    f = f"{bindir}/L{L}.{method}.{k}.q2_0"
    assert os.path.getsize(f) == t.n_bytes, (f, os.path.getsize(f), t.n_bytes)
del r
tmp = out1 + ".tmp"
shutil.copyfile(ista1, tmp)
r = GGUFReader(ista1, "r")
with open(tmp, "r+b") as fh:
    for t in r.tensors:
        if not t.name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
            continue
        L = int(t.name.split(".")[1]); k = t.name.split(".")[2].split("_")[1]
        fh.seek(t.data_offset)
        fh.write(open(f"{bindir}/L{L}.{method}.{k}.q2_0", "rb").read())
os.replace(tmp, out1)
if not os.path.exists(out2):
    os.symlink(os.path.abspath(ista2), out2)
# verify: one tensor read back equals our bytes; one non-expert tensor equals ISTA
r2 = GGUFReader(out1, "r")
m2 = {t.name: t for t in r2.tensors}
t = m2["blk.7.ffn_down_exps.weight"]
assert bytes(t.data.reshape(-1)[:4096]) == open(f"{bindir}/L7.{method}.down.q2_0", "rb").read(4096)
ri = {t.name: t for t in r.tensors}
for n in ("blk.7.attn_qkv.weight", "output.weight", "blk.3.ffn_gate_inp.weight"):
    if n in m2:
        assert bytes(m2[n].data.reshape(-1)[:4096].tobytes()) == bytes(ri[n].data.reshape(-1)[:4096].tobytes()), n
print("ok", out1, os.path.getsize(out1))
