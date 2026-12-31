#!/usr/bin/env python3
"""Part 15: does a basis SHARED across a layer's routed experts (KBVQ-MoE style) capture more of the
expert weights than chance, and does it beat spending the same bits on each expert's own basis?
Weight-only test on Qwen4-35B-A3B (Q8_0 GGUF, dequantised). For each tested tensor (gate/up/down of a layer):
  W_e (rows x cols) for e = 1..256. Input side = the hidden dimension (shared by all experts).
  shared(r): project every W_e onto the top-r right-singular subspace of the stacked [W_1; ...; W_E]
  own(r):    each W_e projected onto its OWN top-r right-singular subspace (best possible per-expert rank r)
  rand(r):   a random r-dim subspace (chance level = r/cols)
Reports captured energy fractions. Shared basis is only useful if shared(r) is close to own(r) for the SAME r
(then experts share structure) and well above rand(r).
Also: mean |cosine| between flattened experts (independence check, as in the DeepSeek study).
usage: shared_basis_test.py GGUF LAYER [LAYER...]
"""
import sys, json
import numpy as np
sys.path.insert(0, sys.argv[1].rsplit("/", 1)[0] + "/../../src/gguf-py")  # unused fallback
from gguf import GGUFReader
from gguf.quants import dequantize

path = sys.argv[1]; layers = [int(x) for x in sys.argv[2:]]
r = GGUFReader(path)
T = {t.name: t for t in r.tensors}
rng = np.random.default_rng(0)
out = []
for L in layers:
    for kind in ("gate", "up", "down"):
        t = T[f"blk.{L}.ffn_{kind}_exps.weight"]
        W = dequantize(t.data, t.tensor_type).astype(np.float32)  # (E, rows, cols)
        W = W.reshape(int(t.shape[2]), int(t.shape[1]), int(t.shape[0])) if W.ndim != 3 else W
        E, R, C = W.shape
        if kind == "down":   # input side of down is the expert's own intermediate dim -> use OUTPUT side (hidden) instead
            W = np.transpose(W, (0, 2, 1)).copy(); E, R, C = W.shape
        tot = float((W ** 2).sum())
        S = W.reshape(E * R, C)
        G = S.T @ S                                  # C x C Gram of stacked experts
        ev, V = np.linalg.eigh(G); V = V[:, ::-1]
        res = {"layer": L, "tensor": kind, "experts": E, "rows": R, "cols": C}
        Q, _ = np.linalg.qr(rng.standard_normal((C, C)).astype(np.float32))
        for rk in (16, 64, 256):
            Vs = V[:, :rk]
            shared = float(((S @ Vs) ** 2).sum()) / tot
            own = 0.0
            for e in range(0, E, 8):                   # every 8th expert (32 experts) for speed
                s = np.linalg.svd(W[e], compute_uv=False)
                own += float((s[:rk] ** 2).sum()) / float((s ** 2).sum())
            own /= len(range(0, E, 8))
            rnd = float(((S @ Q[:, :rk]) ** 2).sum()) / tot
            res[f"r{rk}"] = {"shared": round(shared, 4), "own": round(own, 4), "random": round(rnd, 4)}
        F = W.reshape(E, -1); F = F / np.linalg.norm(F, axis=1, keepdims=True)
        idx = rng.choice(E, 64, replace=False); Cm = np.abs(F[idx] @ F[idx].T); np.fill_diagonal(Cm, np.nan)
        res["mean_abs_cos_between_experts"] = round(float(np.nanmean(Cm)), 5)
        res["chance_abs_cos"] = round(float(np.sqrt(2 / np.pi / F.shape[1])), 5)
        print(json.dumps(res), flush=True); out.append(res)
