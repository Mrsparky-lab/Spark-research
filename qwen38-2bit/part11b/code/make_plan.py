import numpy as np, json, sys
import os
H = os.path.expanduser("~/p11b")
U = {k: np.load(f"{H}/usage/{k}.npy").astype(float) for k in ("wiki", "code", "chat")}
share = {k: v / v.sum(1, keepdims=True) for k, v in U.items()}
comb = (share["wiki"] + share["code"] + share["chat"]) / 3          # [48,512]
order = np.argsort(-comb, 1, kind="stable")                         # most used first
np.save(H + "/usage/order.npy", order)
plan = {}
n1 = int(round(0.55 * 512)); n3 = int(round(0.20 * 512))
for L in range(48):
    plan[str(L)] = {"q1_0": sorted(order[L, 512 - n1:].tolist()), "q3_k": sorted(order[L, :n3].tolist())}
json.dump(plan, open(H + "/plan_gptq.json", "w"))
# cross-domain stability: of the bottom 25%/50% by combined usage, share of hits in each domain
rep = {}
for frac in (0.25, 0.5, 0.55):
    n = int(round(frac * 512))
    rep[f"bottom{int(frac*100)}"] = {k: float(np.mean([share[k][L, order[L, 512 - n:]].sum() for L in range(48)])) for k in share}
for frac in (0.05, 0.10, 0.18, 0.20):
    n = int(round(frac * 512))
    rep[f"top{int(frac*100)}"] = {k: float(np.mean([share[k][L, order[L, :n]].sum() for L in range(48)])) for k in share}
# overlap of top-10% sets across domains
def topset(s, L, n=51): return set(np.argsort(-s[L])[:n].tolist())
ov = {f"{a}-{b}": float(np.mean([len(topset(share[a], L) & topset(share[b], L)) / 51 for L in range(48)])) for a, b in (("wiki","code"),("wiki","chat"),("code","chat"))}
rep["top10_overlap"] = ov
s = np.sort(comb, 1)[:, ::-1]; cs = np.cumsum(s, 1)
rep["combined_top10_share"] = float(cs[:, 50].mean()); rep["combined_bottom50_share"] = float(1 - cs[:, 255].mean())
rep["never_used_all_three"] = int((sum(U.values()) == 0).sum())
json.dump(rep, open(H + "/usage/summary.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
