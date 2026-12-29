#!/usr/bin/env python3
"""Part 9a: per-window distinct-expert bytes and draft-row expert sharing from a decode route log. numpy only.
usage: python -I an9a.py --route route-r0.bin --qbytes qbytes.json --out res9a_route.json
Route log record: header <IIIIIIQQ> (magic, layer, rows, slots, slot, hidden, window, start) + ids u32[rows]
+ picks i32[rows, slots] + weights f32[rows, slots] (hidden states live in a separate file). Pick ids: 0..383 routed,
384 shared expert, 385 = pruned (dropped by the top-p prune)."""
import argparse, json, struct
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--route", required=True)
p.add_argument("--qbytes", required=True)   # per-layer {expert_bytes_all:[..], shared_bytes}
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=1)
a = p.parse_args()
E = 384
HEAD = struct.Struct("<IIIIIIQQ")
rng = np.random.default_rng(a.seed)

q = json.load(open(a.qbytes))
NL = 40
# bytes per rank (TP2 splits every expert's intermediate width in half)
exp_b = np.array([q[str(L)]["expert_bytes_all"][0] / 2 for L in range(NL)])
sh_b = np.array([q[str(L)]["shared_bytes"] / 2 for L in range(NL)])

raw = np.fromfile(a.route, dtype=np.uint8)
o = 0
wins = {}
while o + HEAD.size <= len(raw):
    magic, L, rows, slots, slot, hid, win, start = HEAD.unpack_from(raw, o)
    assert magic == 0x31474C52
    o += HEAD.size
    n = rows * slots
    ids = raw[o:o + rows * 4].view(np.uint32).copy(); o += rows * 4
    pick = raw[o:o + n * 4].view(np.int32).reshape(rows, slots).copy(); o += n * 4
    o += n * 4                      # weights
    w = wins.setdefault(win, {"start": start, "ids": ids, "P": {}})
    w["P"][L] = pick
order = sorted(wins)
W = []
for i, k in enumerate(order):
    w = wins[k]
    if len(w["P"]) != NL:
        continue
    n = len(w["ids"])
    nxt = wins[order[i + 1]]["start"] if i + 1 < len(order) else None
    acc = min(n, nxt - w["start"]) if (nxt is not None and nxt > w["start"]) else None   # None: request end
    # boolean membership [L, rows, E]
    M = np.zeros((NL, n, E), bool)
    for L, pk in w["P"].items():
        for r in range(n):
            v = pk[r][(pk[r] >= 0) & (pk[r] < E)]
            M[L, r, v] = True
    W.append({"n": n, "acc": acc, "M": M, "ids": w["ids"]})
print("windows", len(W))

res = {"windows": len(W), "rows_hist": {}, "note": "per rank, TP2 width split; bytes from the quantization config"}
for w in W:
    res["rows_hist"][str(w["n"])] = res["rows_hist"].get(str(w["n"]), 0) + 1

# ---------- marginals: P(expert e in a row) per layer, over every logged row of windows with <= 6 rows
rows_all = np.concatenate([w["M"] for w in W if w["n"] <= 6], axis=1)     # [L, R, E]
R = rows_all.shape[1]
pm = rows_all.mean(axis=1)                                               # [L, E]
k_row = rows_all.sum(-1).mean()
res["routed_per_row_layer_mean"] = float(k_row)

def u_ind(n):   # expected union of n independent rows with the measured marginals, per layer
    return (1 - (1 - pm) ** n).sum(-1)

# ---------- per window union, by row count
by_n = {}
for w in W:
    u = w["M"].any(axis=1).sum(-1)              # [L] distinct routed experts
    by_n.setdefault(w["n"], []).append(u)
curve = {}
for n in sorted(by_n):
    U = np.array(by_n[n])                       # [windows, L]
    ui = u_ind(n)
    # shuffle baseline: n random rows from random windows (keeps per-row prune-count variance)
    S = min(len(U), 2000)
    us = np.zeros((S, NL))
    for s in range(S):
        idx = rng.integers(0, R, n)
        us[s] = rows_all[:, idx, :].any(axis=1).sum(-1)
    bytes_obs = (U * exp_b).sum(-1).mean() + sh_b.sum()
    bytes_ind = (ui * exp_b).sum() + sh_b.sum()
    curve[str(n)] = {"windows": len(U), "union_per_layer_obs": float(U.mean()), "union_per_layer_indep": float(ui.mean()),
                     "union_per_layer_shuffle": float(us.mean()),
                     "routed_MB_per_rank_obs": float((U * exp_b).sum(-1).mean() / 1e6),
                     "routed_MB_per_rank_indep": float((ui * exp_b).sum() / 1e6),
                     "expert_MB_per_rank_obs_incl_shared": float(bytes_obs / 1e6),
                     "expert_MB_per_rank_indep_incl_shared": float(bytes_ind / 1e6)}
res["by_rows"] = curve
res["shared_MB_per_rank_window"] = float(sh_b.sum() / 1e6)

# ---------- pairwise overlap: rows in the same window vs random rows
def pair_overlap(Ma, Mb):
    inter = (Ma & Mb).sum(-1); return inter
same = []; lag = {}
for w in W:
    if not (2 <= w["n"] <= 6):
        continue
    M = w["M"]
    for i in range(w["n"]):
        for j in range(i + 1, w["n"]):
            ov = (M[:, i] & M[:, j]).sum(-1).mean()
            same.append(ov); lag.setdefault(j - i, []).append(ov)
ri = rng.integers(0, R, (20000, 2))
rnd = (rows_all[:, ri[:, 0]] & rows_all[:, ri[:, 1]]).sum(-1).mean(0)
res["pair_overlap"] = {"same_window_mean_shared_experts_per_layer": float(np.mean(same)),
                       "random_rows_mean": float(rnd.mean()),
                       "indep_expected": float((pm ** 2).sum(-1).mean()),
                       "by_lag": {str(d): float(np.mean(v)) for d, v in sorted(lag.items())}}

# ---------- consecutive accepted tokens (decode order) vs a window's rows
# accepted rows of each window, in order -> a token stream; union of n consecutive accepted tokens
toks = []
for w in W:
    if w["n"] > 6:
        continue
    A = w["acc"] if w["acc"] is not None else 1
    for r in range(A):
        toks.append(w["M"][:, r])
T = np.stack(toks, axis=0)                    # [tokens, L, E]
cons = {}
for n in range(2, 7):
    S = 3000
    st = rng.integers(0, len(T) - n, S)
    cons[str(n)] = float(np.mean([T[s:s + n].any(axis=0).sum(-1).mean() for s in st]))
res["union_consecutive_accepted_tokens"] = cons

# ---------- marginal new experts by row position, accepted vs rejected rows
newe = {}
for w in W:
    if not (2 <= w["n"] <= 6) or w["acc"] is None:
        continue
    M = w["M"]
    seen = M[:, 0].copy()
    for r in range(1, w["n"]):
        new = (M[:, r] & ~seen).sum(-1).mean()
        key = ("acc" if r < w["acc"] else "rej")
        newe.setdefault(key, {}).setdefault(str(r), []).append(float(new))
        seen |= M[:, r]
res["new_experts_per_layer_by_row"] = {k: {r: [float(np.mean(v)), len(v)] for r, v in d.items()} for k, d in newe.items()}

# ---------- per layer union at 6 rows (for the per-layer table)
if 6 in by_n:
    U6 = np.array(by_n[6])
    res["per_layer_union_6rows"] = [round(float(x), 2) for x in U6.mean(0)]
    res["per_layer_indep_6rows"] = [round(float(x), 2) for x in u_ind(6)]

# ---------- same token id -> same routing? (could a drafter pick rows that share experts?)
idrows = {}
for w in W:
    if w["n"] > 6:
        continue
    for r in range(w["n"]):
        idrows.setdefault(int(w["ids"][r]), []).append(w["M"][:, r])
sameid = []
for t, lst in idrows.items():
    if len(lst) >= 2:
        for i in range(min(len(lst) - 1, 4)):
            sameid.append((lst[i] & lst[i + 1]).sum(-1).mean())
res["same_token_id_overlap_per_layer"] = float(np.mean(sameid)) if sameid else None
res["layer_bytes_per_rank_MB"] = {"routed_expert": [round(x / 1e6, 3) for x in exp_b], "shared": round(float(sh_b[0] / 1e6), 3)}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("per_layer_union_6rows", "per_layer_indep_6rows", "layer_bytes_per_rank_MB")}, indent=1))
