"""Part 8a-prep offline acceptance: teacher-forced drafter predictions along the target model's own greedy answers.

With greedy (argmax) verification, a drafted token is accepted iff it equals the target's next token, and drafts
after the first mismatch are discarded, so the accepted run from position i equals the number of consecutive
teacher-forced matches starting at i (the drafter's own drafts equal the true prefix until the first miss).
Per answer position we store: target, full-vocab argmax, shortlist+context argmax, its probability (restricted softmax),
flag probability. Contexts > ctx use a sliding window with >= ctx/2 tokens of left context.
usage: python -I eval8.py --data DIR --ckpt best.pt --out pos_NAME.npz [--split dstest]
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--split", default="dstest")
p.add_argument("--layers", type=int, default=8)
p.add_argument("--dim", type=int, default=512)
p.add_argument("--ctx", type=int, default=1024)
a = p.parse_args()
sys.argv = [sys.argv[0], "--data", a.data, "--out", "/tmp/p8x", "--name", "x", "--mix", "dsdev:1", "--layers", str(a.layers), "--dim", str(a.dim), "--ctx", str(a.ctx)]
# reuse the exact model definition from train8.py without running its training loop
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train8.py")).read().split("model = Drafter()")[0]
g = {"__name__": "train8_defs"}
exec(compile(src, "train8.py", "exec"), g)
dev = "cuda"
model = g["Drafter"]().to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev)); model.eval()
V = g["V"]
sl = torch.from_numpy(np.load(os.path.join(a.data, "shortlist.npy"))).to(dev)
inS = torch.zeros(V, dtype=torch.bool, device=dev); inS[sl] = True
tok = np.fromfile(os.path.join(a.data, f"{a.split}.tok.bin"), dtype=np.uint32).astype(np.int64)
docs = np.load(os.path.join(a.data, f"docs_{a.split}.npy"))
C = a.ctx
R = {k: [] for k in ("doc", "dom", "tgt", "full", "restr", "conf", "flag", "fullconf")}
with torch.no_grad():
    for di, (o, L, rs, dom) in enumerate(docs):
        t = torch.from_numpy(tok[o:o + L]).to(dev)
        # first occurrence of each token in the doc -> allowed(j) = inS | firstocc < j
        first = torch.full((V,), 1 << 30, dtype=torch.long, device=dev)
        first.scatter_reduce_(0, t, torch.arange(L, device=dev), reduce="amin")
        js = np.arange(max(rs, 1), L)  # target positions
        starts = np.where(js - 1 < C, 0, ((js - 1 - C) // (C // 2) + 1) * (C // 2))
        for s in np.unique(starts):
            jj = js[starts == s]
            w = t[s:min(L, s + C)].unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.hidden(w)[0]
            hp = h[torch.from_numpy(jj - 1 - s).to(dev)]
            logits = F.linear(hp.float(), model.tok.weight.float())
            flag = torch.sigmoid(model.flag(hp.float()).squeeze(1))
            jt = torch.from_numpy(jj).to(dev)
            allowed = inS.unsqueeze(0) | (first.unsqueeze(0) < jt.unsqueeze(1))
            lr = logits.masked_fill(~allowed, float("-inf"))
            pr = torch.softmax(lr, -1); conf, ra = pr.max(-1)
            fp = torch.softmax(logits, -1).max(-1).values
            R["doc"].append(np.full(len(jj), di)); R["dom"].append(np.full(len(jj), dom))
            R["tgt"].append(t[jt].cpu().numpy()); R["full"].append(logits.argmax(-1).cpu().numpy()); R["restr"].append(ra.cpu().numpy())
            R["conf"].append(conf.cpu().numpy()); R["flag"].append(flag.cpu().numpy()); R["fullconf"].append(fp.cpu().numpy())
R = {k: np.concatenate(v) for k, v in R.items()}
R["oos"] = np.fromfile(os.path.join(a.data, f"{a.split}.oos.bin"), dtype=np.uint8)  # per-token, indexed via docs if needed
np.savez_compressed(a.out, **{k: v for k, v in R.items() if k != "oos"})
for d, nm in ((0, "code"), (1, "chat")):
    m = R["dom"] == d
    print(nm, "positions", int(m.sum()), "top1 full %.3f restr %.3f" % ((R["full"][m] == R["tgt"][m]).mean(), (R["restr"][m] == R["tgt"][m]).mean()), flush=True)
