#!/usr/bin/env python3
"""Part 11e: write repaired per-block scales into a copy of our Q2_0 GGUF. Only the 2-byte fp16 scale of each 18-byte
Q2_0 block changes; the 16 code bytes are verified identical for every routed-expert tensor afterwards.
Shards without expert tensors are symlinked. usage: export_scales.py SRC_SHARD1 scales_fp16.pt OUT_DIR TAG"""
import os, shutil, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/p11/src/llama.cpp/gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType as QT
first, scp, outdir, tag = sys.argv[1:5]
sc = torch.load(scp)
n = int(first.split("-of-")[1][:5])
files = [first.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, n + 1)]
os.makedirs(outdir, exist_ok=True)
stats = {"tensors": 0, "blocks": 0, "scale_changed": 0, "code_bytes_checked": 0, "rel_scale_change_mean_abs": []}
for f in files:
    r = GGUFReader(f, "r")
    tg = [t for t in r.tensors if "_exps.weight" in t.name]
    out = os.path.join(outdir, os.path.basename(f).replace("P11C-gptq", f"P11E-{tag}"))
    if not tg:
        if not os.path.exists(out): os.symlink(os.path.abspath(f), out)
        continue
    shutil.copyfile(f, out + ".tmp")
    with open(out + ".tmp", "r+b") as fh:
        for t in tg:
            assert t.tensor_type == QT.Q2_0, (t.name, t.tensor_type)
            L = int(t.name.split(".")[1]); k = t.name.split(".")[2].split("_")[1]
            if f"{L}.{k}" not in sc:  # layer 40 = MTP layer, unused by llama.cpp here: left untouched
                continue
            b = np.array(t.data).reshape(-1, 18).copy()
            new = sc[f"{L}.{k}"].detach().numpy().astype(np.float16).reshape(-1)
            assert new.size == b.shape[0], (t.name, new.size, b.shape)
            assert np.isfinite(new.astype(np.float32)).all()
            old = b[:, :2].copy().view(np.float16).reshape(-1)
            stats["scale_changed"] += int((old != new).sum()); stats["blocks"] += int(b.shape[0]); stats["tensors"] += 1
            stats["rel_scale_change_mean_abs"].append(float(np.mean(np.abs(new.astype(np.float32) / np.where(old == 0, 1, old).astype(np.float32) - 1))))
            b[:, :2] = new.view(np.uint8).reshape(-1, 2)
            fh.seek(t.data_offset); fh.write(b.tobytes())
    os.replace(out + ".tmp", out)
    r2 = {t.name: t for t in GGUFReader(out, "r").tensors}
    for t in r.tensors:
        a0 = np.asarray(t.data).reshape(-1); a1 = np.asarray(r2[t.name].data).reshape(-1)
        if t in tg:
            assert np.array_equal(a0.reshape(-1, 18)[:, 2:], a1.reshape(-1, 18)[:, 2:]), t.name  # codes identical
            stats["code_bytes_checked"] += int(a0.size // 18 * 16)
        else:
            assert np.array_equal(a0.view(np.uint8), a1.view(np.uint8)), t.name
assert stats["tensors"] == 3 * 40, stats["tensors"]
stats["rel_scale_change_mean_abs"] = float(np.mean(stats["rel_scale_change_mean_abs"]))
print(json.dumps(stats))
json.dump(stats, open(os.path.join(outdir, "export_stats.json"), "w"))
