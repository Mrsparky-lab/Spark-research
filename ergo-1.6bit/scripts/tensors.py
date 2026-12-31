#!/usr/bin/env python3
# p13b: dump tensor table (name, type, shape, n_elements) from all shards + key metadata
import sys, json, glob
sys.path.insert(0, sys.argv[1])  # gguf-py dir
from gguf import GGUFReader
out = {"tensors": [], "kv": {}}
for f in sorted(glob.glob(sys.argv[2] + "/*.gguf")):
    r = GGUFReader(f, "r")
    if not out["kv"]:
        for k, fld in r.fields.items():
            if k.startswith("tokenizer.ggml.") and k not in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
                continue
            try:
                v = fld.contents()
            except Exception:
                v = "?"
            if isinstance(v, (list, str)) and len(str(v)) > 300:
                v = str(v)[:300]
            out["kv"][k] = v
    for t in r.tensors:
        out["tensors"].append([t.name, t.tensor_type.name, [int(x) for x in t.shape], int(t.n_elements), int(t.n_bytes)])
json.dump(out, open(sys.argv[3], "w"))
print(len(out["tensors"]), "tensors")
