"""Part 3f plot: final validation loss vs true linear-layer bits per weight.

Usage: python -I plot_3f.py <results/3f dir> <out png>
Reads <dir>/<run>/summary.json. Seeds of the same configuration are averaged (min-max shown as error bars).
Earlier parts' points (dense A, ternary B, 2-bit Qs / Qa from Part 3e) are added as fixed reference values.
"""
import glob, json, os, re, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

d, out = sys.argv[1], sys.argv[2]
groups = defaultdict(list)
for f in glob.glob(os.path.join(d, "*", "summary.json")):
    s = json.load(open(f))
    cfg = re.sub(r"-s\d+$", "", s["name"])
    groups[cfg].append((s["linear_bits_per_weight"], s["final_val_loss"]))


def series(prefix):
    pts = []
    for cfg, v in groups.items():
        if cfg.startswith(prefix):
            x = sum(a for a, _ in v) / len(v)
            ys = [b for _, b in v]
            pts.append((x, sum(ys) / len(ys), min(ys), max(ys)))
    return sorted(pts)


fig, ax = plt.subplots(figsize=(9, 5.5))
for prefix, lab, st in [("cbL-", "learned codebook (vector QAT)", "o-"), ("cbE-", "fixed lattice codebook (E8 / D_g ball)", "s--")]:
    p = series(prefix)
    if p:
        ax.errorbar([a[0] for a in p], [a[1] for a in p], yerr=[[a[1] - a[2] for a in p], [a[3] - a[1] for a in p]],
                    fmt=st, capsize=3, label=lab)
for prefix, lab, mk in [("bin-", "binary ±1 x row scale (BitNet-2023 style)", "v"), ("sp24q2", "2:4 sparse + 2-bit (mask counted)", "D"),
                        ("mix", "half blocks 2-bit, half binary", "P")]:
    p = series(prefix)
    if p:
        ax.errorbar([a[0] for a in p], [a[1] for a in p], yerr=[[a[1] - a[2] for a in p], [a[3] - a[1] for a in p]],
                    fmt=mk, ms=8, capsize=3, label=lab)
ref = [(1.60, 1.707, "ternary B (Part 3/3e)"), (2.0, 1.678, "2-bit {±0.5,±1.5} (3e)"), (2.0, 1.775, "2-bit {-1,0,1,2} (3e)")]
for x, y, lab in ref:
    ax.plot([x], [y], "x", ms=9, mew=2, label=lab)
ax.axhline(1.622, color="k", ls=":", label="dense BF16 A (16 bits) 1.622")
ax.set_xscale("log", base=2)
ax.set_xticks([0.6, 0.8, 1, 1.2, 1.6, 2, 2.5, 3])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("true bits per linear-layer weight (codes + row scales + codebook; embeddings BF16 not included)")
ax.set_ylabel("validation loss after 130M tokens")
ax.set_title("Part 3f: 8x448 TinyStories model, quality vs bits per weight")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out, dpi=130)
print("wrote", out)
