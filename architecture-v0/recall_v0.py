"""Part 10: long-range copy test (zero-shot, teacher-forced).

A 32-token span of TinyStories validation text S is placed at the start, followed by
D tokens of other validation text (filler), followed by S again. We measure how often
the model's top-1 prediction is right on tokens 2..32 of the second copy. The control
replaces the first copy with a different span, so the control accuracy is what the
model gets from ordinary language modelling alone. "copy gain" = test - control.
For models with learned positions only lengths up to the training context are run.

Usage: python -I recall_v0.py --ckpt <run>/ckpt.pt --data <tok_dir> --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v0 import LM  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--gaps", default="64,192,1024,4096,16384")
p.add_argument("--trials", type=int, default=48)
p.add_argument("--span", type=int, default=32)
args = p.parse_args()
dev = "cuda"
meta = json.load(open(os.path.join(args.data, "meta.json")))
ck = torch.load(args.ckpt, map_location="cpu")
cfg = ck["cfg"]
model = LM(cfg, meta["vocab"]).to(dev)
model.load_state_dict(ck["state"])
model.eval()
val = np.asarray(np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")).astype(np.int64)
S = args.span
res = {"cfg": cfg, "recall": []}
for D in [int(x) for x in args.gaps.split(",")]:
    if cfg["pos"] == "learned" and 2 * S + D > cfg["ctx"]:
        res["recall"].append(dict(gap=D, skipped="learned positions end at the training context"))
        continue
    rng = np.random.RandomState(1000 + D)
    acc = {False: 0, True: 0}
    n = 0
    for t in range(args.trials):
        a, b, f = rng.randint(0, len(val) - 40000, 3)
        span, other, filler = val[a:a + S], val[b:b + S], val[f:f + D]
        for ctrl in (False, True):
            seq = np.concatenate([other if ctrl else span, filler, span])
            x = torch.from_numpy(seq)[None].to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)[0]
            st = S + D  # position of the first token of the second copy
            pred = lg[st:st + S - 1].argmax(-1)
            acc[ctrl] += (pred == x[0, st + 1:st + S]).sum().item()
        n += S - 1
    r = dict(gap=D, total_len=2 * S + D, trials=args.trials, copy_acc=acc[False] / n, control_acc=acc[True] / n,
             copy_gain=(acc[False] - acc[True]) / n)
    print(json.dumps(r), flush=True)
    res["recall"].append(r)
json.dump(res, open(args.out, "w"), indent=1)
