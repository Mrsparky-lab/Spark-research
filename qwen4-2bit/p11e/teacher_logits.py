#!/usr/bin/env python3
"""Part 11e: run the 4-bit teacher (UD-Q4_K_XL experts dequantised, BF16 rest) over the training rows and keep, for every
position, the top-32 token ids and their log-probabilities (full-vocabulary log-softmax). Resumable."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
import p11e_model as PM

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--splits", default="val,train")
ap.add_argument("--rows", type=int, default=0, help="train rows; 0 = all")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--status", default="")
a = ap.parse_args()
model = PM.load_model("teacher")
meta = json.load(open(f"{a.data}/meta.json")); S = meta["seq"]
for split in a.splits.split(","):
    X = np.fromfile(f"{a.data}/{split}.u32", dtype=np.uint32).reshape(-1, S)
    N = len(X) if (a.rows == 0 or split != "train") else min(a.rows, len(X))
    fi = f"{a.data}/{split}.tk_idx.i32"; fl = f"{a.data}/{split}.tk_lp.f16"; fp = f"{a.data}/{split}.tk_done"
    mode = "r+" if os.path.exists(fi) else "w+"
    I = np.memmap(fi, dtype=np.int32, mode=mode, shape=(N, S, a.k))
    Lp = np.memmap(fl, dtype=np.float16, mode=mode, shape=(N, S, a.k))
    done = int(open(fp).read()) if os.path.exists(fp) else 0
    t0 = time.time(); tok = 0
    for r0 in range(done, N, a.bs):
        r1 = min(r0 + a.bs, N)
        x = torch.from_numpy(X[r0:r1].astype(np.int64)).cuda()
        with torch.no_grad():
            h = PM.hidden(model, x)
            for b in range(r1 - r0):
                lp = F.log_softmax(model.lm_head(h[b]).float(), -1)
                v, i = lp.topk(a.k, -1)
                I[r0 + b] = i.cpu().numpy(); Lp[r0 + b] = v.half().cpu().numpy()
        tok += (r1 - r0) * S
        if (r0 // a.bs) % 10 == 0 or r1 == N:
            I.flush(); Lp.flush(); open(fp, "w").write(str(r1))
            el = time.time() - t0
            st = {"split": split, "rows_done": r1, "rows": N, "tok_per_s": tok / el, "eta_min": (N - r1) * S / max(tok / el, 1) / 60}
            print(json.dumps(st), flush=True)
            if a.status: json.dump(st, open(a.status, "w"))
    I.flush(); Lp.flush(); open(fp, "w").write(str(N))
print("done", flush=True)
