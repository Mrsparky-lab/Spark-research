#!/usr/bin/env python3
"""Part 11b: write an extra GGUF shard holding per-layer expert groups of mixed types.
usage: build_shard.py VARIANT_JSON OUT.gguf
variant json: {"name":..., "q1_frac":0.25, "q3_frac":0.18}  (fractions of 512 experts per layer, by usage rank)
Groups per layer: g0 = Q2_0 (Part 11 v2 GPTQ bins), g1 = Q1_0 rarest experts, g2 = Q3 (gate/up Q3_K, down Q4_0) most used.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/p11b/src/llama.cpp/gguf-py"))
from gguf import GGUFWriter, GGMLQuantizationType as QT

var = json.load(open(sys.argv[1])); out = sys.argv[2]
H = os.path.expanduser("~/p11b")
order = np.load(var.get("order", f"{H}/usage/order.npy"))
MIX = var.get("mix", "mix")
NE = 512
# bytes per expert per tensor kind and format
BPE = {"q2_0": {"gate": 460800, "up": 460800, "down": 460800},
       "q1_0": {"gate": 230400, "up": 230400, "down": 230400},
       "q3_k": {"gate": 704000, "up": 704000, "down": 921600}}
RB = {"q2_0": {"gate": 720, "up": 720, "down": 180}, "q1_0": {"gate": 360, "up": 360, "down": 90},
      "q3_k": {"gate": 1100, "up": 1100, "down": 360}}
QTY = {"q2_0": {k: QT.Q2_0 for k in ("gate", "up", "down")}, "q1_0": {k: QT.Q1_0 for k in ("gate", "up", "down")},
       "q3_k": {"gate": QT.Q3_K, "up": QT.Q3_K, "down": QT.Q4_0}}
ROWS = {"gate": 640, "up": 640, "down": 2560}

def expert_bytes(fmt, L, k, experts):
    """return uint8 array [len(experts), rows, row_bytes]"""
    if fmt == "q2_0":
        mm = np.memmap(f"{H}/links/q2v2/L{L}.gptq.{k}.q2_0", np.uint8, "r").reshape(NE, ROWS[k], RB[fmt][k])
        return np.ascontiguousarray(mm[experts])
    meta = json.load(open(f"{H}/{MIX}/L{L}.{fmt}.json"))
    have = meta["experts"]; pos = {e: i for i, e in enumerate(have)}
    mm = np.memmap(f"{H}/{MIX}/L{L}.{fmt}.{k}.bin", np.uint8, "r").reshape(len(have), ROWS[k], RB[fmt][k])
    return np.ascontiguousarray(mm[[pos[e] for e in experts]])

w = GGUFWriter(out, "qwen4exp")
tot_bits = 0; tot_w = 0; counts = {"q1_0": 0, "q2_0": 0, "q3_k": 0}
for L in range(48):
    n1 = int(round(var["q1_frac"] * NE)); n3 = int(round(var["q3_frac"] * NE))
    o = order[L]
    groups = {"q3_k": sorted(o[:n3].tolist()), "q1_0": sorted(o[NE - n1:].tolist()) if n1 else [],
              "q2_0": sorted(o[n3:NE - n1].tolist())}
    if var.get("rand3"):  # control: all Q2_0 in 3 random groups, measures rounding noise of the group path
        pr = np.random.default_rng(L).permutation(NE)
        parts = [sorted(pr[:100].tolist()), sorted(pr[100:350].tolist()), sorted(pr[350:].tolist())]
    g = 0
    jobs = [("q2_0", p) for p in parts] if var.get("rand3") else [(f, groups[f]) for f in ("q2_0", "q1_0", "q3_k")]
    for fmt, ex in jobs:
        if not ex:
            continue
        counts[fmt] += len(ex)
        for k in ("gate", "up", "down"):
            arr = expert_bytes(fmt, L, k, ex)
            w.add_tensor(f"blk.{L}.ffn_{k}_exps_g{g}.weight", arr, raw_dtype=QTY[fmt][k])
            tot_bits += arr.size * 8; tot_w += len(ex) * 640 * 2560
        mp = np.zeros((NE, 1), np.float32); mk = np.zeros((NE, 1), np.float32)
        for i, e in enumerate(ex):
            mp[e, 0] = i; mk[e, 0] = 1.0
        w.add_tensor(f"blk.{L}.p11b_map_g{g}.weight", mp)
        w.add_tensor(f"blk.{L}.p11b_mask_g{g}.weight", mk)
        g += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=False); w.close()
info = {"name": var["name"], "expert_bpw": tot_bits / tot_w, "expert_GB": tot_bits / 8 / 1e9, "counts": counts,
        "shard_bytes": os.path.getsize(out)}
print(json.dumps(info))
json.dump(info, open(out + ".json", "w"))
