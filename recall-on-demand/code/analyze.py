"""Part 4 analysis of the teacher-forced pass (CPU, numpy only)."""
import sys, os, json
import numpy as np

W = os.path.expanduser("~/p4-work")
z = np.load(W + "/out/tf.npz")
meta = json.load(open(W + "/out/tf_meta.json"))
DOM = ["code", "chat", "prose"]
SKIP = 16  # ignore first positions of each window (no context)


def get(d):
    r = {k.split("__")[1]: z[k] for k in z.files if k.startswith(d + "__")}
    return {k: v[:, SKIP:] for k, v in r.items()}


R = {d: get(d) for d in DOM}
R["all"] = {k: np.concatenate([R[d][k] for d in DOM], 0) for k in R["code"]}


def auroc(score, label):
    """P(score_pos > score_neg); label True = positive."""
    score = score.ravel().astype(np.float64); label = label.ravel().astype(bool)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    # average ties
    s_sorted = score[order]
    _, idx, cnt = np.unique(s_sorted, return_index=True, return_counts=True)
    for i, c in zip(idx, cnt):
        if c > 1:
            ranks[order[i:i + c]] = (2 * i + c + 1) / 2
    npos, nneg = label.sum(), (~label).sum()
    return float((ranks[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


out = {"meta": meta, "skip_first_positions": SKIP}
signals = {"entropy": lambda r: r["s_ent"], "1-maxprob": lambda r: 1 - r["s_max"], "-margin": lambda r: -r["s_mar"]}

# 1. agreement
for d in DOM + ["all"]:
    r = R[d]
    agree = r["s_arg"] == r["b_arg"]
    out.setdefault("agreement", {})[d] = {
        "n_tokens": int(agree.size),
        "argmax_agree": float(agree.mean()),
        "small_top1_acc": float((r["s_arg"] == r["tgt"]).mean()),
        "big_top1_acc": float((r["b_arg"] == r["tgt"]).mean()),
        "big_argmax_in_small_top5": float((r["s_top5"] == r["b_arg"][..., None]).any(-1).mean()),
        "small_ppl": float(np.exp(-r["s_lp"].mean())),
        "big_ppl": float(np.exp(-r["b_lp"].mean())),
    }
    # 2. AUROC predicting disagreement, and predicting "small wrong on true token while big right"
    dis = ~agree
    hurt = (r["s_arg"] != r["tgt"]) & (r["b_arg"] == r["tgt"])
    gain = r["b_lp"] - r["s_lp"]
    top_gain = gain > np.quantile(gain, 0.8)
    for name, f in signals.items():
        sc = f(r)
        out.setdefault("auroc_disagree", {}).setdefault(d, {})[name] = auroc(sc, dis)
        out.setdefault("auroc_small_wrong_big_right", {}).setdefault(d, {})[name] = auroc(sc, hurt)
        out.setdefault("auroc_top20pct_logprob_gain", {}).setdefault(d, {})[name] = auroc(sc, top_gain)


# 3. recall curve
def curve(r, score, rates):
    s = score.ravel(); slp, blp = r["s_lp"].ravel(), r["b_lp"].ravel()
    agree = (r["s_arg"] == r["b_arg"]).ravel()
    order = np.argsort(-s, kind="stable")
    small_nll, big_nll = -slp.mean(), -blp.mean()
    rows = []
    for q in rates:
        k = int(round(q * len(s)))
        rec = np.zeros(len(s), bool); rec[order[:k]] = True
        mix_lp = np.where(rec, blp, slp)
        nll = -mix_lp.mean()
        rows.append({"recall_rate": q, "mixed_ppl": float(np.exp(nll)),
                     "ppl_gap_closed": float((small_nll - nll) / (small_nll - big_nll)),
                     "big_argmax_recovered": float((agree | rec).mean()),
                     "disagreements_caught": float(rec[~agree].mean()) if (~agree).any() else 1.0,
                     "threshold": float(s[order[k - 1]]) if k > 0 else None})
    return rows


RATES = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
for d in DOM + ["all"]:
    r = R[d]
    out.setdefault("recall_curve", {})[d] = {
        "entropy": curve(r, r["s_ent"], RATES),
        "1-maxprob": curve(r, 1 - r["s_max"], RATES),
        "oracle_disagree": curve(r, (r["s_arg"] != r["b_arg"]).astype(float) + 1e-6 * (r["b_lp"] - r["s_lp"]), RATES),
        "oracle_gain": curve(r, r["b_lp"] - r["s_lp"], RATES),
    }


# 4. run lengths between recalls (entropy gate, global thresholds from 'all')
def runs(mask_rows):
    gaps = []
    for row in mask_rows:
        idx = np.flatnonzero(row)
        if len(idx) == 0:
            continue
        gaps += list(np.diff(idx) - 1)
    return np.array(gaps)


allent = R["all"]["s_ent"].ravel()
for q in [0.05, 0.1, 0.2, 0.3]:
    th = np.quantile(allent, 1 - q)
    for d in DOM + ["all"]:
        m = R[d]["s_ent"] > th
        g = runs(m)
        rec_ev = m.sum()
        # bursts: count recall "events" = maximal consecutive runs of flagged tokens
        events = sum(int((np.diff(np.concatenate([[0], row.astype(int)])) == 1).sum()) for row in m)
        # stretch-level: tokens accepted per recall event if big verifies whole stretch at once
        out.setdefault("run_lengths", {}).setdefault(f"recall_{int(q*100)}pct", {})[d] = {
            "entropy_threshold": float(th), "recall_rate_in_domain": float(m.mean()),
            "gap_mean": float(g.mean()), "gap_median": float(np.median(g)), "gap_p90": float(np.quantile(g, 0.9)),
            "frac_gaps_zero": float((g == 0).mean()), "frac_gaps_ge8": float((g >= 8).mean()),
            "recall_events_per_1k_tokens": 1000 * events / m.size,
            "tokens_per_recall_event": m.size / max(events, 1),
            "mean_event_len": float(rec_ev / max(events, 1))}

json.dump(out, open(W + "/out/analysis.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ["agreement", "auroc_disagree"]}, indent=1))
