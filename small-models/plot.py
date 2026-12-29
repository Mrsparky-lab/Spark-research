"""Plot validation loss vs tokens and vs wall time from results/*/log.jsonl.

Usage: python -I plot.py <results_dir>
Writes val_loss_vs_tokens.png and val_loss_vs_wall.png into <results_dir>.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

root = sys.argv[1]
LABELS = {"A": "A dense BF16 (8x448)", "B": "B ternary (8x448)", "C": "C ternary deep-thin (16x320)",
          "D": "D supermask k=50% (8x448)", "Dwide": "D-wide supermask (8x576)"}
runs = {}
for r in LABELS:
    f = os.path.join(root, r, "log.jsonl")
    if os.path.exists(f):
        recs = [json.loads(l) for l in open(f)]
        runs[r] = [x for x in recs if "val_loss" in x]

for xkey, fname, xlabel, scale in (("tokens", "val_loss_vs_tokens.png", "training tokens (millions)", 1e6),
                                    ("wall", "val_loss_vs_wall.png", "wall time incl. eval (minutes, runs shared a GPU)", 60)):
    plt.figure(figsize=(7, 4.5), dpi=110)
    for r, recs in runs.items():
        recs = [x for x in recs if x["tokens"] > 0]
        plt.plot([x[xkey] / scale for x in recs], [x["val_loss"] for x in recs], label=LABELS[r], lw=1.6)
    plt.xlabel(xlabel); plt.ylabel("validation loss (nats/token)")
    plt.ylim(1.0, 4.0); plt.grid(alpha=0.3); plt.legend(); plt.title("TinyStories, 8k BPE, ctx 256, single seed")
    plt.tight_layout(); plt.savefig(os.path.join(root, fname)); plt.close()
print("ok", list(runs))
