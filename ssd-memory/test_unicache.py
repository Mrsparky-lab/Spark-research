"""Part 5e: correctness check of unicache.cu / unimem.py on a random table file (rows compared bit for bit)."""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unimem import load_lib, UniLayer, UniService, bag

lib = load_lib(sys.argv[1]); path = sys.argv[2]
NR, D = 262144, 448; RB = D * 2; RPP = 4096 // RB
g = torch.Generator().manual_seed(0)
vals = torch.randn(NR, D, generator=g).to(torch.bfloat16)
perm = np.random.RandomState(1).permutation(NR)            # physical order
pos = np.empty(NR, np.int32); pos[perm] = np.arange(NR, dtype=np.int32)
raw = vals.view(torch.int16).numpy().view(np.uint8)
buf = np.zeros((NR // RPP, 4096), np.uint8)
buf[:, :RPP * RB] = raw[perm].reshape(NR // RPP, RPP * RB)
buf.tofile(path); os.sync()
gv = vals.cuda()
ok = True
for where in ("gpu", "pinned"):
    for frac in (0.0, 0.1, 1.0):
        for pf in (0, 1):
            hot = np.random.RandomState(2).permutation(NR)[: int(frac * NR)]
            L = UniLayer(lib, path, vals, pos, hot, where)
            svc = UniService(lib, [L], pf)
            rs = np.random.RandomState(3)
            for n in (128, 4096, 65536, 128, 1):
                for rep in range(3):
                    idx = torch.from_numpy(rs.randint(0, NR, n)).cuda()
                    if pf:
                        L.prefetch(idx[: n // 2]); time.sleep(0.002)
                    rows = L.fetch(idx).clone()
                    torch.cuda.synchronize()
                    good = torch.equal(rows, gv[idx])
                    if not good:
                        ok = False; print("MISMATCH", where, frac, pf, n, rep, flush=True)
            # embedding_bag on gathered rows == embedding_bag on the full table
            idx = torch.from_numpy(rs.randint(0, NR, 32 * 4 * 32)).cuda(); w = torch.softmax(torch.randn(32 * 4, 32, device="cuda"), -1)
            ref = F.embedding_bag(idx.view(-1, 32), gv, per_sample_weights=w.to(torch.bfloat16), mode="sum").view(-1, 4, D).sum(1)
            got = bag(L.fetch(idx), w, 32, 4, D)
            same = torch.equal(ref, got); ok &= same
            st = L.stats(); svc.stop(); L.close()
            print(where, frac, "pf" if pf else "-", "bag_identical", same, st, flush=True)
print("ALL OK" if ok else "FAILED")
os.remove(path)
