"""Sanity checks on dequantisation + nibble-order test.

Nibble order cannot be seen from norms (both nibbles share a 1x32 scale).
Test: the per-input-channel column-norm profile of routed w1/w3 should
correlate with that of the (unpacked FP8) shared expert; swapping nibbles
permutes adjacent input channels and should lower that correlation.
"""
import sys, json
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq

root, out = sys.argv[1], sys.argv[2]
layers = [int(x) for x in sys.argv[3:]]
res = {}
for L in layers:
    ly = dq.Layer(root, L)
    r = {"n_experts": ly.n_experts}
    sh = {w: ly.shared(w) for w in ("w1", "w2", "w3")}
    for w in sh:
        r[f"shared_{w}_shape"] = list(sh[w].shape)
        r[f"shared_{w}_finite"] = bool(np.isfinite(sh[w]).all())
        r[f"shared_{w}_rms"] = float(np.sqrt((sh[w] ** 2).mean()))
    corr = {}
    for order in (True, False):
        dq.LOW_FIRST = order
        prof = np.zeros(5120)
        for e in range(0, ly.n_experts, 24):
            W = ly.expert(e, "w1")
            prof += (W ** 2).sum(0)
        sp = (sh["w1"] ** 2).sum(0)
        corr["low_first" if order else "high_first"] = float(np.corrcoef(np.log(prof + 1e-30), np.log(sp + 1e-30))[0, 1])
    r["colnorm_corr_vs_shared"] = corr
    dq.LOW_FIRST = True
    st = []
    for e in (0, 1, 100, 383):
        for w in ("w1", "w2", "w3"):
            W = ly.expert(e, w)
            st.append([e, w, list(W.shape), bool(np.isfinite(W).all()), float(np.sqrt((W ** 2).mean())), float(np.abs(W).max())])
    r["expert_stats"] = st
    s = np.fromfile(f"{root}/L{L}/" + ly.man[f"layers.{L}.ffn.experts.0.w1.scale"]["file"], dtype=np.uint8)
    r["w1_scale_exponent_range"] = [int(s.min()) - 127, int(s.max()) - 127]
    nw = ly.norm_weight()
    r["ffn_norm_weight_mean_abs"] = float(np.abs(nw).mean()) if nw is not None else None
    res[L] = r
    print(L, json.dumps(r)[:900], flush=True)
json.dump(res, open(out, "w"), indent=1)
