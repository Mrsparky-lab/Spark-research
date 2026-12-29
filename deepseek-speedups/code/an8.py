#!/usr/bin/env python3
"""Accept-log analysis: per-round rows/keep, round time by rows (single-stream spans), acceptance by depth.
usage: python3 -I an8.py accept.jsonl [--t0 NS --t1 NS] [--json out.json]"""
import json, sys, collections, statistics as st
path = sys.argv[1]
args = sys.argv[2:]
t0 = t1 = None; jout = None
i = 0
while i < len(args):
    if args[i] == "--t0": t0 = int(args[i + 1]); i += 2
    elif args[i] == "--t1": t1 = int(args[i + 1]); i += 2
    elif args[i] == "--json": jout = args[i + 1]; i += 2
    else: sys.exit("bad arg")
ch = {}; cm = collections.defaultdict(list)
for l in open(path):
    try: e = json.loads(l)
    except Exception: continue
    if t0 and e["t"] < t0: continue
    if t1 and e["t"] > t1: continue
    if e["ev"] == "choose": ch[e["r"]] = e
    else: cm[e["r"]].append(e)
rs = sorted(ch)
res = {"rounds": len(rs)}
# single-slot rounds: one ask, one commit; round time = next round's choose t - this choose t (same slot, consecutive)
by_rows = collections.defaultdict(list)
keep_by_rows = collections.defaultdict(list)
depth_acc = collections.Counter(); depth_tot = collections.Counter()
keeps = []; rowsl = []
for a, b in zip(rs, rs[1:]):
    e = ch[a]
    if len(e["asks"]) != 1 or len(cm.get(a, [])) != 1: continue
    c = cm[a][0]
    if c["finished"]: continue
    dt = (ch[b]["t"] - e["t"]) / 1e6
    if b != a + 1 or dt > 500: continue
    by_rows[c["rows"]].append(dt)
    keep_by_rows[c["rows"]].append(c["keep"])
    keeps.append(c["keep"]); rowsl.append(c["rows"])
    if c["drafted"]:
        for d in range(1, c["rows"]):
            depth_tot[d] += 1
            if c["keep"] > d: depth_acc[d] += 1
res["single_rounds"] = len(keeps)
res["keep_mean"] = st.mean(keeps) if keeps else None
res["rows_mean"] = st.mean(rowsl) if rowsl else None
res["ms_by_rows"] = {r: {"n": len(v), "median_ms": round(st.median(v), 2), "mean_keep": round(st.mean(keep_by_rows[r]), 2)} for r, v in sorted(by_rows.items())}
res["accept_by_depth"] = {d: round(depth_acc[d] / depth_tot[d], 3) for d in sorted(depth_tot)}
allms = [x for v in by_rows.values() for x in v]
res["ms_per_round_median"] = round(st.median(allms), 2) if allms else None
res["tok_per_round"] = res["keep_mean"]
print(json.dumps(res, indent=1))
if jout: json.dump(res, open(jout, "w"), indent=1)
