#!/usr/bin/env python3
"""Part 5b offline analysis of the router log (route-r0.bin [+ hidden-r0.bin]); numpy only.
usage: python -I an5b.py --route route-r0.bin [--hidden hidden-r0.bin --model MODELDIR] --out res5b.json
Model numbers (expert bytes, SSD bandwidth, base decode time) come from args; everything else is measured from the log."""
import argparse, json, os, struct, glob
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--route", required=True)
p.add_argument("--hidden", default=None)
p.add_argument("--model", default=None)
p.add_argument("--out", required=True)
p.add_argument("--experts", type=int, default=384)
p.add_argument("--topk", type=int, default=6)
p.add_argument("--expert-mb", type=float, default=13.3)   # measured: one routed expert in the 2.9-bit pack
p.add_argument("--ssd-gbs", type=float, default=12.0)     # 2 ranks x ~6 GB/s NVMe each (each rank reads its half of an expert)
p.add_argument("--base-ms", type=float, default=10.0)     # all-in-RAM ms/token (single stream, live engine ~100 tok/s on code)
a = p.parse_args()
E, K = a.experts, a.topk
HEAD = struct.Struct("<IIIIIIQQ")

# ---------------- parse
recs = []
raw = np.fromfile(a.route, dtype=np.uint8)
o = 0
while o + HEAD.size <= len(raw):
    magic, L, rows, slots, slot, hid, win, start = HEAD.unpack_from(raw, o)
    if magic != 0x31474C52:
        raise SystemExit("bad magic at %d" % o)
    o += HEAD.size
    n = rows * slots
    need = rows * 4 + n * 8
    if o + need > len(raw):
        break
    ids = raw[o:o + rows * 4].view(np.uint32).copy(); o += rows * 4
    pick = raw[o:o + n * 4].view(np.int32).reshape(rows, slots).copy(); o += n * 4
    wts = raw[o:o + n * 4].view(np.float32).reshape(rows, slots).copy(); o += n * 4
    recs.append((win, slot, start, L, ids, pick, wts))
print("records", len(recs))
layers = sorted({r[3] for r in recs})
NL = max(layers) + 1

# ---------------- windows -> accepted rows
wins = {}
for win, slot, start, L, ids, pick, wts in recs:
    w = wins.setdefault((win, slot), {"start": start, "ids": ids, "L": {}})
    w["L"][L] = (pick, wts)
order = sorted(wins.items(), key=lambda kv: kv[0][0])
byslot = {}
for (win, slot), w in order:
    byslot.setdefault(slot, []).append(w)
tokens = []    # list of per-token routing: np.int16 [NL, K] (-1 = none), in decode order
rounds = []    # per window: union sets per layer (all rows incl. rejected drafts), accepted count
for slot, ws in byslot.items():
    for i, w in enumerate(ws):
        nxt = ws[i + 1]["start"] if i + 1 < len(ws) else None
        n = len(w["ids"])
        if nxt is not None and nxt > w["start"]:
            acc = min(n, nxt - w["start"])
        else:
            acc = 1   # request boundary or last window: only the pending row is surely real
        un = {}
        for L, (pick, wts) in w["L"].items():
            ok = (pick >= 0) & (pick < E)
            un[L] = set(pick[ok].tolist())
        rounds.append({"rows": n, "acc": acc, "union": un})
        for j in range(acc):
            t = np.full((NL, K), -1, np.int16)
            for L, (pick, wts) in w["L"].items():
                ex = [int(x) for x in pick[j] if 0 <= x < E][:K]
                t[L, :len(ex)] = ex
            tokens.append(t)
T = np.stack(tokens) if tokens else np.zeros((0, NL, K), np.int16)
NT = len(T)
print("accepted tokens", NT, "windows", len(rounds), "layers", layers)
res = {"tokens": NT, "windows": len(rounds), "layers_logged": len(layers), "experts": E, "topk": K,
       "rows_per_window_mean": float(np.mean([r["rows"] for r in rounds])) if rounds else 0,
       "accepted_per_window_mean": float(np.mean([r["acc"] for r in rounds])) if rounds else 0}

# slots dropped by the top-p prune
valid = T >= 0
res["routed_per_token_layer_mean"] = float(valid.sum(-1)[:, layers].mean()) if NT else 0

# ---------------- skew
skew = {}
shares = {f: [] for f in (0.05, 0.1, 0.2, 0.5)}
unused = []
ent = []
counts = np.zeros((NL, E), np.int64)
for L in layers:
    x = T[:, L, :].ravel(); x = x[x >= 0]
    c = np.bincount(x, minlength=E)
    counts[L] = c
    s = np.sort(c)[::-1]; tot = s.sum()
    for f in shares:
        shares[f].append(float(s[:int(round(f * E))].sum() / tot))
    unused.append(int((c == 0).sum()))
    pr = c[c > 0] / tot
    ent.append(float(-(pr * np.log2(pr)).sum()))
res["skew"] = {"top%d%%_share_mean" % int(f * 100): float(np.mean(v)) for f, v in shares.items()}
res["skew"].update({"top10%_share_min": float(np.min(shares[0.1])), "top10%_share_max": float(np.max(shares[0.1])),
                    "unused_experts_per_layer_mean": float(np.mean(unused)),
                    "entropy_bits_mean": float(np.mean(ent)), "entropy_bits_uniform": float(np.log2(E))})
res["skew_per_layer_top10"] = {str(L): round(v, 4) for L, v in zip(layers, shares[0.1])}


# ---------------- cache hit rate vs size (per layer caches, equal size per layer)
def lru_hits(seq_sets, C):
    from collections import OrderedDict
    hit = acc = 0
    cache = OrderedDict()
    for s in seq_sets:
        for e in s:
            acc += 1
            if e in cache:
                hit += 1; cache.move_to_end(e)
            else:
                cache[e] = 1
                if len(cache) > C:
                    cache.popitem(last=False)
        # (order within a token doesn't matter much)
    return hit, acc


sizes = [0.05, 0.1, 0.2, 0.25, 0.3, 0.5, 0.75]
half = NT // 2
cache = {}
for f in sizes:
    C = max(1, int(round(f * E)))
    lh = la = sh = sa = 0
    for L in layers:
        seq = [set(int(x) for x in T[i, L] if x >= 0) for i in range(NT)]
        h, ac = lru_hits(seq, C); lh += h; la += ac
        # static "pinned hot set": the C most used experts of the first half, measured on the second half
        c1 = np.bincount(T[:half, L, :].ravel()[T[:half, L, :].ravel() >= 0], minlength=E)
        hot = set(np.argsort(-c1)[:C].tolist())
        x2 = T[half:, L, :].ravel(); x2 = x2[x2 >= 0]
        sh += int(np.isin(x2, list(hot)).sum()); sa += len(x2)
    cache["%d%%" % int(f * 100)] = {"experts_per_layer": C, "lru_hit": lh / max(la, 1), "pinned_hit_2nd_half": sh / max(sa, 1)}
res["cache_hit_vs_size"] = cache

# window-level: the union of experts over all verified rows (what one verify round actually reads)
if rounds:
    ul = [np.mean([len(r["union"].get(L, ())) for r in rounds]) for L in layers]
    res["union_experts_per_layer_per_window_mean"] = float(np.mean(ul))

# ---------------- next-layer predictability from routing alone
pred = {}
for d in (1, 2, 3):
    rec = []; rec_prev = []
    for L in layers:
        if L + d not in layers:
            continue
        # co-occurrence P(e' at L+d | e at L) from the first half
        M = np.zeros((E, E), np.float32)
        for i in range(half):
            a_ = [x for x in T[i, L] if x >= 0]; b_ = [x for x in T[i, L + d] if x >= 0]
            for x in a_:
                M[x, b_] += 1
        for i in range(half, NT):
            a_ = [x for x in T[i, L] if x >= 0]; b_ = set(int(x) for x in T[i, L + d] if x >= 0)
            if not a_ or not b_:
                continue
            sc = M[a_].sum(0)
            top = set(np.argsort(-sc)[:K].tolist())
            rec.append(len(top & b_) / len(b_))
            # baseline: the previous token's experts at layer L+d
            if i > 0:
                pb = set(int(x) for x in T[i - 1, L + d] if x >= 0)
                rec_prev.append(len(pb & b_) / len(b_))
    pred["L+%d" % d] = {"cooccurrence_top6_recall": float(np.mean(rec)) if rec else None,
                        "prev_token_same_layer_recall": float(np.mean(rec_prev)) if rec_prev else None}
res["predict_from_routing"] = pred

# ---------------- next-layer predictability from the hidden state (layer L+1's router on layer L's input)
if a.hidden and a.model and os.path.exists(a.hidden):
    import json as _j
    idx = {}
    for f in glob.glob(os.path.join(a.model, "*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = _j.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__" and (k.endswith("ffn.gate.weight") or k.endswith("ffn.gate.bias")):
                idx[k] = (f, 8 + n, v)
    def load(k):
        f, base, v = idx[k]
        o0, o1 = v["data_offsets"]
        with open(f, "rb") as fh:
            fh.seek(base + o0); b = fh.read(o1 - o0)
        if v["dtype"] == "BF16":
            return (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
        return np.frombuffer(b, {"F32": np.float32, "F16": np.float16}[v["dtype"]]).astype(np.float32).reshape(v["shape"])
    names = sorted(idx)
    res["hidden_router_keys_found"] = len(names)
    G = {}; B = {}
    for k in names:
        import re
        m = re.search(r"layers\.(\d+)\.", k)
        if not m:
            continue
        L = int(m.group(1))
        if k.endswith("gate.weight"):
            G[L] = load(k)
        else:
            B[L] = load(k).ravel()
    hraw = np.fromfile(a.hidden, dtype=np.uint8)
    o = 0; got = {}
    while o + HEAD.size <= len(hraw):
        magic, L, rows, slots, slot, hid, win, start = HEAD.unpack_from(hraw, o); o += HEAD.size
        nb = rows * hid * 2
        if o + nb > len(hraw):
            break
        x = (hraw[o:o + nb].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(rows, hid); o += nb
        got[(win, slot, L)] = x
    hr = {1: [], 2: [], 3: []}; self_rec = []
    for (win, slot, L), x in got.items():
        w = wins.get((win, slot))
        if w is None:
            continue
        for d in (0, 1, 2, 3):
            Ln = L + d
            if Ln not in G or Ln not in w["L"]:
                continue
            sc = x @ G[Ln].T
            s = np.sqrt(np.logaddexp(0, sc))
            sel = s + (B[Ln] if Ln in B else 0)
            top = np.argsort(-sel, axis=1)[:, :K]
            actual = w["L"][Ln][0]
            for j in range(x.shape[0]):
                act = set(int(e) for e in actual[j] if 0 <= e < E)
                if not act:
                    continue
                r_ = len(set(top[j].tolist()) & act) / len(act)
                (self_rec if d == 0 else hr[d]).append(r_)
    res["predict_from_hidden"] = {"same_layer_check_recall": float(np.mean(self_rec)) if self_rec else None,
                                  **{"L+%d_top6_recall" % d: (float(np.mean(v)) if v else None) for d, v in hr.items()},
                                  "samples": len(self_rec)}

# ---------------- SSD offload model (per token, single stream, all 40 MoE layers; a miss reads one whole expert)
mb = a.expert_mb
model = {}
recall1 = (res.get("predict_from_hidden", {}) or {}).get("L+1_top6_recall") or pred["L+1"]["cooccurrence_top6_recall"] or 0
routed = res["routed_per_token_layer_mean"] * len(layers)
for f, v in cache.items():
    for pol in ("lru_hit", "pinned_hit_2nd_half"):
        miss = (1 - v[pol]) * routed           # expert reads per token
        mb_tok = miss * mb
        io_ms = mb_tok / (a.ssd_gbs * 1000) * 1000
        no_pf = 1000 / (a.base_ms + io_ms)
        # prefetch: the predicted share of misses is read during the previous layer's compute (overlap up to compute time)
        hid_ms = min(io_ms * recall1, a.base_ms)
        pf = 1000 / (a.base_ms + io_ms - hid_ms)
        model["%s %s" % (f, pol.split("_")[0])] = {"ssd_MB_per_token": round(mb_tok, 1), "tok_s_no_prefetch": round(no_pf, 1),
                                                   "tok_s_prefetch": round(pf, 1)}
res["ssd_model"] = {"assumptions": {"expert_MB": mb, "ssd_GBs": a.ssd_gbs, "all_in_RAM_ms_per_token": a.base_ms,
                                    "prefetch_recall_used": recall1},
                    "rows": model}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("skew_per_layer_top10",)}, indent=1)[:4000])
