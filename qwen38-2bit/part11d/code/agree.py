#!/usr/bin/env python3
"""Part 11d: greedy agreement of each run's 8 fixed answers with a reference run.
usage: agree.py RESDIR REF RUN [RUN...]  -> per run: identical answers of 8, mean shared prefix (words, % of ref answer)"""
import json, os, sys

root, ref, *runs = sys.argv[1:]

def load(name):
    p = os.path.join(root, name, "agree.jsonl")
    return [json.loads(l)["text"] for l in open(p)] if os.path.exists(p) else None

R = load(ref)
out = {}
for name in runs:
    X = load(name)
    if X is None or R is None:
        continue
    same = 0; pref = []; pref_w = []
    for a, b in zip(R, X):
        same += a.strip() == b.strip()
        wa, wb = a.split(), b.split()
        k = 0
        while k < min(len(wa), len(wb)) and wa[k] == wb[k]:
            k += 1
        pref_w.append(k)
        pref.append(k / max(1, len(wa)))
    out[name] = {"identical": same, "of": len(R), "mean_prefix_words": round(sum(pref_w) / len(pref_w), 1),
                 "mean_prefix_frac": round(sum(pref) / len(pref), 3), "prefix_words": pref_w}
    print(name, json.dumps(out[name]))
json.dump(out, open(os.path.join(root, f"agree_vs_{ref}.json"), "w"), indent=1)
