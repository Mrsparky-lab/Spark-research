#!/usr/bin/env python3
"""summ.py TAG: per-repeat, per-domain decode tok/s and ms/round from the engine's done lines (matched to the
client's requests by order and token count), plus the clock log. Prints JSON."""
import json, os, re, statistics as st, sys
TAG = sys.argv[1]
O = os.path.expanduser("~/p9b/win/out")
done = []
for l in open(f"{O}/done-{TAG}.log"):
    m = dict(re.findall(r"([\w/]+)=([^\s]+)", l))
    try:
        done.append({"tokens": int(m["tokens"]), "rounds": int(m["rounds"]), "decode": float(m["decode"]), "toks": float(m["tok/s"]),
                     "acc": m.get("accepted")})
    except (KeyError, ValueError):
        pass
# requests in order: ref8 (8), then rep1 code, rep1 chat, rep2 ..., each 6 requests
res = {"tag": TAG, "requests": len(done), "reps": {}}
idx = 8
for rep in (1, 2, 3):
    for dom in ("code", "chat"):
        f = f"{O}/t-{TAG}-{rep}-{dom}.jsonl"
        if not os.path.exists(f):
            continue
        n = sum(1 for l in open(f) if l.strip())
        seg = done[idx: idx + n]; idx += n
        if not seg:
            continue
        tok = sum(d["tokens"] for d in seg); dec = sum(d["decode"] for d in seg); rnd = sum(d["rounds"] for d in seg)
        res["reps"][f"{rep}-{dom}"] = {"n": len(seg), "tokens": tok, "rounds": rnd, "decode_s": round(dec, 3),
                                       "tok_s": round(tok / dec, 2), "ms_per_round": round(1000 * dec / rnd, 3),
                                       "tok_per_round": round(tok / rnd, 3)}
for dom in ("code", "chat"):
    v = [r for k, r in res["reps"].items() if k.endswith(dom)]
    if v:
        res[dom] = {"tok_s_mean": round(st.mean(r["tok_s"] for r in v), 2), "tok_s_min": min(r["tok_s"] for r in v),
                    "tok_s_max": max(r["tok_s"] for r in v), "ms_per_round_mean": round(st.mean(r["ms_per_round"] for r in v), 3),
                    "tokens": v[0]["tokens"], "rounds": v[0]["rounds"]}
clk = f"{O}/clocks-{TAG}.log"
if os.path.exists(clk):
    txt = open(clk).read()   # loaded samples only (power > 30 W): idle gaps between requests drop the clock by design
    wk = [int(c) for c, p in re.findall(r"worker (\d+)MHz,\d+,([\d.]+)W", txt) if float(p) > 30]
    hd = [int(c) for c, p in re.findall(r"head (\d+)MHz,\d+,([\d.]+)W", txt) if float(p) > 30]
    wt = [int(t) for t in re.findall(r"worker \d+MHz,(\d+),", txt)]
    res["clocks"] = {"head_min": min(hd) if hd else None, "worker_min": min(wk) if wk else None, "worker_max": max(wk) if wk else None,
                     "worker_gpu_temp_max": max(wt) if wt else None, "loaded_samples": len(wk)}
print(json.dumps(res, indent=1))
