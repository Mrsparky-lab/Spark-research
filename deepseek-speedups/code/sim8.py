"""Part 8a-prep: acceptance simulation along held-out target answers + modelled tokens/s.

Acceptance (measured offline): walk each held-out answer in verify rounds. Round at position i with draft length k:
accepted a = consecutive matches from i (capped at k, and at the first position where a stop rule fires);
the verify pass also yields one bonus token, so the round commits a+1 tokens.
tokens/round = answer tokens / rounds;  accepted/round = tokens/round - 1.

Drafter variants:
  full     : argmax over the full 129k head (upper bound; the head is 66M params, not cache-sized)
  sl       : argmax over shortlist (8k) + tokens already in the context (cache-sized)
  sl+flag  : as sl, but when the out-of-shortlist flag fires the full head is read for that token (counts as fallback)
  sl+conf  : as sl, drafting stops early when the restricted top-1 probability < tau

Speed model (all MODELLED, constants below, see README for sources):
  verify pass for n tokens: T_v(n) = T_OTHER + T_EXP * D(n)/D(5), D(n) = 384*(1-(1-6/384)^n) distinct routed experts
  per layer under independent uniform routing (pessimistic); 'flat' variant: T_v(n) = T_v(5).
  (a) built-in MTP: 3.6 tokens/round, 44 ms/round (quoted teardown numbers), MTP draft m=4, per-token acceptance p
      solved from 1+p+..+p^4 = 3.6.
  (b) CPU drafter alone, draft length k: round = T_v(k+1) + k * t_cpu.
  (c) hybrid: MTP drafts 4 tokens, then the CPU drafter (fed the MTP tokens) extends while its confidence >= tau,
      up to e_max tokens. Extension only counts if all 4 MTP tokens were accepted (prob p^4).
      round = T_MTP + T_v(5 + e_drafted) + (4 + e_drafted) * t_cpu.
      Extension acceptance: 'indep' = CPU gated run from any position; 'easy' = CPU gated run at i+4 given the CPU
      drafter itself matched i..i+3 (proxy for 'MTP fully accepted here' - correlated easy stretches).
usage: python -I sim8.py --pos pos_ft.npz [--pos2 name=pos_pre.npz] --cpu_us 180 --out results.json
"""
import argparse, json
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--pos", required=True)
p.add_argument("--extra", nargs="*", default=[], help="name=npz for extra models (acceptance only)")
p.add_argument("--cpu_us", type=float, required=True, help="CPU drafter us/token at typical context (measured)")
p.add_argument("--out", required=True)
a = p.parse_args()
T_ROUND, MTP_TOK, T_MTP = 44.0, 3.6, 3.5
T_V5 = T_ROUND - T_MTP
T_OTHER = 14.0  # ms: attention, shared expert, dense parts, launch gaps / host loop at n=5 (assumed)
T_EXP = T_V5 - T_OTHER
D = lambda n: 384 * (1 - (1 - 6 / 384) ** n)
Tv = {"uniform": lambda n: T_OTHER + T_EXP * D(n) / D(5), "flat": lambda n: T_V5}
pm = np.roots([1, 1, 1, 1, 1 - MTP_TOK]); pm = float([r.real for r in pm if abs(r.imag) < 1e-9 and 0 < r.real < 1][0])
tcpu = a.cpu_us / 1000


def runs(match, stop, docs):
    """per position: consecutive (match & ~stop) run length within the same doc (stop fires before drafting that token)"""
    ok = match & ~stop
    r = np.zeros(len(ok) + 1, np.int64)
    for i in range(len(ok) - 1, -1, -1):
        r[i] = r[i + 1] + 1 if ok[i] and (i + 1 == len(ok) or docs[i + 1] == docs[i]) else (1 if ok[i] else 0)
    # stop run at doc boundary
    return r[:-1]


def drafted_len(stop, docs, k):
    """tokens drafted from i: until stop fires or k (counts only positions in the same doc)"""
    s = np.zeros(len(stop) + 1, np.int64)
    for i in range(len(stop) - 1, -1, -1):
        s[i] = 0 if stop[i] else (1 + (s[i + 1] if i + 1 < len(stop) and docs[i + 1] == docs[i] else 0))
    return np.minimum(s[:-1], k)


def walk(run, dl, docs, k):
    """simulate rounds; returns tokens/round, mean drafted/round"""
    n = len(run); i = 0; rounds = 0; drafted = 0
    ends = np.r_[np.nonzero(np.diff(docs))[0] + 1, n]
    start = 0
    for e in ends:
        i = start
        while i < e:
            acc = min(run[i], k, e - i - 1) if i < e else 0
            drafted += min(dl[i], k)
            rounds += 1; i += acc + 1
        start = e
    return n / rounds, drafted / rounds


def accept_table(R, mask=None):
    sel = np.ones(len(R["tgt"]), bool) if mask is None else mask
    docs = R["doc"][sel]; tgt = R["tgt"][sel]
    out = {}
    nostop = np.zeros(sel.sum(), bool)
    flag = R["flag"][sel] > 0.5
    variants = {"full": (R["full"][sel] == tgt, nostop),
                "sl": (R["restr"][sel] == tgt, nostop),
                "sl+flag": (np.where(flag, R["full"][sel], R["restr"][sel]) == tgt, nostop)}
    for tau in (0.3, 0.5, 0.7):
        variants[f"sl+conf{tau}"] = (R["restr"][sel] == tgt, R["conf"][sel] < tau)
    for name, (m, stop) in variants.items():
        run = runs(m, stop, docs)
        row = {"top1": float(m.mean())}
        for k in range(1, 9):
            dl = drafted_len(stop, docs, k)
            tpr, dpr = walk(run, dl, docs, k)
            row[f"k{k}"] = {"tok_per_round": round(tpr, 3), "accepted_per_round": round(tpr - 1, 3), "drafted_per_round": round(dpr, 3)}
        out[name] = row
    out["fallback_rate_flag"] = float(flag.mean())
    out["true_oos_rate"] = float((R["restr"][sel] != tgt)[(R["full"][sel] == tgt)].mean()) if True else None
    out["positions"] = int(sel.sum())
    return out


def hybrid(R, sel, tau, emax, mode):
    docs = R["doc"][sel]; tgt = R["tgt"][sel]
    m = R["restr"][sel] == tgt; conf = R["conf"][sel]
    stop = conf < tau
    run = runs(m, stop, docs)
    dl = drafted_len(stop, docs, emax)
    ext_acc = np.minimum(run, emax).astype(float); ext_dr = dl.astype(float)
    # extension starts 4 tokens after the round start; restrict to positions with >= 4 tokens of history in-doc
    same = np.r_[docs[4:] == docs[:-4], np.zeros(4, bool)]
    if mode == "indep":
        idx = np.nonzero(same)[0] + 4
        idx = idx[idx < len(m)]
        E_acc, E_dr = ext_acc[idx].mean(), ext_dr[idx].mean()
    else:  # easy: CPU drafter matched the 4 positions MTP drafted
        cpu_run_plain = runs(m, np.zeros(len(m), bool), docs)
        st = np.nonzero(same & (cpu_run_plain >= 4))[0]
        E_acc, E_dr = ext_acc[st + 4].mean(), ext_dr[st + 4].mean()
    return E_acc, E_dr


R = dict(np.load(a.pos))
res = {"assumptions": {"T_round_ms": T_ROUND, "mtp_tokens_per_round": MTP_TOK, "T_mtp_draft_ms": T_MTP, "T_other_ms": T_OTHER,
                       "T_expert_ms_at_n5": T_EXP, "mtp_draft_len": 4, "mtp_per_token_accept_p": round(pm, 4), "cpu_ms_per_token": tcpu},
       "acceptance": {}}
for nm, mask in (("all", None), ("code", R["dom"] == 0), ("chat", R["dom"] == 1)):
    res["acceptance"][nm] = accept_table(R, mask)
for spec in a.extra:
    nm, path = spec.split("=")
    Rx = dict(np.load(path))
    res.setdefault("acceptance_" + nm, {})
    for dn, mask in (("all", None), ("code", Rx["dom"] == 0), ("chat", Rx["dom"] == 1)):
        res["acceptance_" + nm][dn] = accept_table(Rx, mask)
# ---- speed model
speed = {"a_mtp": {"tok_per_round": MTP_TOK, "round_ms": T_ROUND, "tok_s": round(MTP_TOK / T_ROUND * 1000, 1)}}
for dn, mask in (("all", None), ("code", R["dom"] == 0), ("chat", R["dom"] == 1)):
    acc = res["acceptance"][dn]
    for vt in ("uniform", "flat"):
        best = None
        for var in ("sl", "sl+conf0.5"):
            for k in range(1, 9):
                tpr = acc[var][f"k{k}"]["tok_per_round"]; dpr = acc[var][f"k{k}"]["drafted_per_round"]
                rt = Tv[vt](dpr + 1) + dpr * tcpu
                ts = tpr / rt * 1000
                if best is None or ts > best["tok_s"]:
                    best = {"variant": var, "k": k, "tok_per_round": tpr, "drafted": dpr, "round_ms": round(rt, 2), "tok_s": round(ts, 1)}
        speed[f"b_cpu_{dn}_{vt}"] = best
        sel = np.ones(len(R["tgt"]), bool) if mask is None else mask
        for mode in ("indep", "easy"):
            bh = None
            for tau in (0.5, 0.7, 0.9):
                for emax in (1, 2, 4, 8):
                    E_acc, E_dr = hybrid(R, sel, tau, emax, mode)
                    tpr = MTP_TOK + pm ** 4 * E_acc
                    rt = T_MTP + Tv[vt](5 + E_dr) + (4 + E_dr) * tcpu
                    ts = tpr / rt * 1000
                    if bh is None or ts > bh["tok_s"]:
                        bh = {"tau": tau, "e_max": emax, "ext_accepted_if_reached": round(E_acc, 3), "ext_drafted": round(E_dr, 3),
                              "tok_per_round": round(tpr, 3), "round_ms": round(rt, 2), "tok_s": round(ts, 1)}
            speed[f"c_hybrid_{dn}_{vt}_{mode}"] = bh
res["speed"] = speed
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res["speed"], indent=1))
for dn in ("all", "code", "chat"):
    A = res["acceptance"][dn]
    print(dn, "top1 full %.3f sl %.3f" % (A["full"]["top1"], A["sl"]["top1"]), "fallback", round(A["fallback_rate_flag"], 3),
          "| sl tok/round k1..8:", [A["sl"][f"k{k}"]["tok_per_round"] for k in range(1, 9)])
