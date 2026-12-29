"""Part 3d: ternary B (8 x 896) vs deep-thin ternary C (32 x 448), both 77.07 M linear weights, 4-bit embeddings/head.

1. Light LR check: lr in {1e-3, 2e-3, 4e-3} for each shape, short runs (--lr_tokens, cosine over the short budget).
2. Main runs: best LR per shape, seeds 1234/1235/1236, the same token budget for every run. The budget is set
   from the LR-check throughput so that the six runs fit in --main_minutes.
Runs one job at a time on the GPU. Writes <out>/status.txt for progress monitoring.
Usage: python -I run_3d.py --code <dir with train.py> --out <runs dir> --data <tok dir>
"""
import argparse, json, os, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--out", required=True)
p.add_argument("--data", required=True)
p.add_argument("--py", default=sys.executable)
p.add_argument("--lr_tokens", type=float, default=6e6)
p.add_argument("--lrs", default="1e-3,2e-3,4e-3")
p.add_argument("--main_minutes", type=float, default=80)
p.add_argument("--max_budget", type=float, default=120e6)
p.add_argument("--seeds", default="1234,1235,1236")
args = p.parse_args()

SHAPES = {"B": dict(layers=8, dim=896), "C": dict(layers=32, dim=448)}
STATUS = os.path.join(args.out, "status.txt")
os.makedirs(args.out, exist_ok=True)


def status(s):
    with open(STATUS, "w") as f:
        f.write(time.strftime("%H:%M ") + s + "\n")


def train(name, shape, lr, tokens, seed, eval_every):
    sh = SHAPES[shape]
    summ = os.path.join(args.out, name, "summary.json")
    if os.path.exists(summ):
        return json.load(open(summ))
    cmd = [args.py, "-I", os.path.join(args.code, "train.py"), "--name", name, "--variant", "ternary",
           "--layers", str(sh["layers"]), "--dim", str(sh["dim"]), "--lr", str(lr), "--tokens", str(tokens),
           "--seed", str(seed), "--emb_bits", "4", "--emb_group", "64", "--eval_every", str(eval_every),
           "--data", args.data, "--out", args.out, "--max_minutes", "90"]
    with open(os.path.join(args.out, name + ".out"), "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not os.path.exists(summ):
        raise SystemExit(f"{name} failed ({r.returncode})")
    return json.load(open(summ))


lrs = [float(x) for x in args.lrs.split(",")]
check = {}
n = 0
for shape in SHAPES:
    for lr in lrs:
        n += 1
        status(f"LR check {n}/{len(lrs) * 2}: {shape} lr {lr:g}")
        s = train(f"lr-{shape}-{lr:g}", shape, lr, args.lr_tokens, 1234, 2e6)
        check[(shape, lr)] = s
best = {sh: min(lrs, key=lambda lr: check[(sh, lr)]["final_val_loss"]) for sh in SHAPES}
tps = {sh: check[(sh, best[sh])]["tok_s"] for sh in SHAPES}
seeds = [int(x) for x in args.seeds.split(",")]
budget = args.main_minutes * 60 / (len(seeds) * sum(1 / t for t in tps.values()))
step = 128 * 256
budget = int(min(budget, args.max_budget) // step) * step
json.dump(dict(lr_check={f"{k[0]}@{k[1]:g}": dict(val=v["final_val_loss"], tok_s=v["tok_s"]) for k, v in check.items()},
               best_lr=best, tok_s=tps, budget_tokens=budget), open(os.path.join(args.out, "plan.json"), "w"), indent=1)
k = 0
for seed in seeds:
    for shape in SHAPES:
        k += 1
        status(f"main {k}/{len(seeds) * 2}: {shape} seed {seed} lr {best[shape]:g} budget {budget / 1e6:.1f}M")
        train(f"main-{shape}-s{seed}", shape, best[shape], budget, seed, 4e6)
status("done")
