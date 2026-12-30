#!/usr/bin/env python3
"""Part 11c: copy a llama.cpp-quantised split model whose routed experts are already Q2_0 and overwrite the
routed-expert tensors of layers L0-L1 in place (same type, same byte size) with our packed GPTQ/RTN bytes.
Shards without target tensors are symlinked. usage: assemble.py CONTAINER_SHARD1 BIN_DIR METHOD OUT_DIR L0-L1"""
import os, shutil, sys
sys.path.insert(0, os.path.expanduser("~/p11/src/llama.cpp/gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType as QT
first, bindir, method, outdir, lay = sys.argv[1:6]
l0, l1 = [int(x) for x in lay.split("-")]
KEYS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
n = int(first.split("-of-")[1][:5])
files = [first.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, n + 1)]
os.makedirs(outdir, exist_ok=True)
done = 0
for f in files:
    r = GGUFReader(f, "r")
    tg = [t for t in r.tensors if t.name.endswith(KEYS) and l0 <= int(t.name.split(".")[1]) <= l1]
    out = os.path.join(outdir, os.path.basename(f).replace("P11C", f"P11C-{method}"))
    if not tg:
        if not os.path.exists(out): os.symlink(os.path.abspath(f), out)
        continue
    for t in tg:
        assert t.tensor_type == QT.Q2_0, (t.name, t.tensor_type)
        L = int(t.name.split(".")[1]); k = t.name.split(".")[2].split("_")[1]
        assert os.path.getsize(f"{bindir}/L{L}.{method}.{k}.q2_0") == t.n_bytes, t.name
    shutil.copyfile(f, out + ".tmp")
    with open(out + ".tmp", "r+b") as fh:
        for t in tg:
            L = int(t.name.split(".")[1]); k = t.name.split(".")[2].split("_")[1]
            fh.seek(t.data_offset); fh.write(open(f"{bindir}/L{L}.{method}.{k}.q2_0", "rb").read())
    os.replace(out + ".tmp", out)
    r2 = {t.name: t for t in GGUFReader(out, "r").tensors}
    for t in tg[:3] + tg[-3:]:
        L = int(t.name.split(".")[1]); k = t.name.split(".")[2].split("_")[1]
        assert bytes(r2[t.name].data.reshape(-1)[:4096]) == open(f"{bindir}/L{L}.{method}.{k}.q2_0", "rb").read(4096)
    for t in r.tensors:
        if t not in tg and t.n_bytes > 4096:
            assert bytes(r2[t.name].data.reshape(-1)[:4096].tobytes()) == bytes(t.data.reshape(-1)[:4096].tobytes()), t.name
            break
    done += len(tg)
assert done == 3 * (l1 - l0 + 1), done
print("ok", outdir, done, "tensors replaced")
