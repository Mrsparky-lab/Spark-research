import os, sys, numpy as np
sys.path.insert(0, os.path.expanduser("~/p11b/src/llama.cpp/gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT
base = sys.argv[1]; out = sys.argv[2]
r1 = GGUFReader(base); T = {t.name: t for t in r1.tensors}
r2 = GGUFReader(base.replace("00001-of", "00002-of")); T.update({t.name: t for t in r2.tensors})
w = GGUFWriter(out, "qwen4exp"); rng = np.random.default_rng(0)
for L in (0, 20, 47):
    perm = rng.permutation(512); parts = [np.sort(perm[:100]), np.sort(perm[100:350]), np.sort(perm[350:])]
    for g, ex in enumerate(parts):
        for k in ("gate", "up", "down"):
            t = T[f"blk.{L}.ffn_{k}_exps.weight"]; assert t.tensor_type == QT.Q2_0
            a = np.asarray(t.data).reshape(512, int(t.shape[1]), -1)
            w.add_tensor(f"blk.{L}.ffn_{k}_exps_g{g}.weight", np.ascontiguousarray(a[ex]), raw_dtype=QT.Q2_0)
        mp = np.zeros((512, 1), np.float32); mk = np.zeros((512, 1), np.float32)
        mp[ex, 0] = np.arange(len(ex)); mk[ex, 0] = 1
        w.add_tensor(f"blk.{L}.p11b_map_g{g}.weight", mp); w.add_tensor(f"blk.{L}.p11b_mask_g{g}.weight", mk)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); print("ok", os.path.getsize(out))
