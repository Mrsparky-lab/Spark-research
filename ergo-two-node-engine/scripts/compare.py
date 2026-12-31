# p13c: compare greedy texts of variants vs base. usage: compare.py base.json other.json...
import json, sys, os
def load(p): return {r["prompt"]: r for r in json.load(open(p))}
base = load(sys.argv[1])
for p in sys.argv[2:]:
    o = load(p)
    cells = []
    for k, b in base.items():
        t = o[k]["text"]; bt = b["text"]
        n = 0
        while n < min(len(t), len(bt)) and t[n] == bt[n]:
            n += 1
        cells.append(f"{k}:{'SAME' if t == bt else f'diverge@{n}/{len(bt)}ch'}")
    print(os.path.basename(p), " ".join(cells))
