"""Part 5f: correctness check of unicache5f.cu on a random table file (rows compared bit for bit), including
read-ahead racing the demand reads and several layer instances served at once from different CUDA streams."""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unimem5f import load_lib, UniLayer, UniService, bag, layer_stats

lib = load_lib(sys.argv[1], True); path = sys.argv[2]
NR, D = 262144, 448; RB = D * 2; RPP = 4096 // RB
g = torch.Generator().manual_seed(0)
vals = torch.randn(NR, D, generator=g).to(torch.bfloat16)
perm = np.random.RandomState(1).permutation(NR)
pos = np.empty(NR, np.int32); pos[perm] = np.arange(NR, dtype=np.int32)
raw = vals.view(torch.int16).numpy().view(np.uint8)
buf = np.zeros((NR // RPP, 4096), np.uint8)
buf[:, :RPP * RB] = raw[perm].reshape(NR // RPP, RPP * RB)
buf.tofile(path); os.sync()
gv = vals.cuda()
ok = True
for pfmax in (512, 8):
    lib.uc_config(pfmax, 0)
    for where in ("gpu", "pinned"):
        for frac in (0.0, 0.1, 1.0):
            for pf in (0, 1):
                hot = np.random.RandomState(2).permutation(NR)[: int(frac * NR)]
                Ls = [UniLayer(lib, path, vals, pos, hot, where) for _ in range(2)]
                svc = UniService(lib, Ls, pf)
                rs = np.random.RandomState(3)
                streams = [torch.cuda.Stream() for _ in Ls]
                for n in (128, 4096, 65536, 128, 1):
                    for rep in range(3):
                        idxs = [torch.from_numpy(rs.randint(0, NR, n)).cuda() for _ in Ls]
                        torch.cuda.synchronize()
                        outs = []
                        for L, s, idx in zip(Ls, streams, idxs):
                            with torch.cuda.stream(s):
                                if pf:
                                    L.prefetch(idx[: n // 2])  # no sleep: read-ahead races the demand reads
                                outs.append(L.fetch(idx).clone())
                        torch.cuda.synchronize()
                        for o, idx in zip(outs, idxs):
                            if not torch.equal(o, gv[idx]):
                                ok = False; print("MISMATCH", pfmax, where, frac, pf, n, rep, flush=True)
                idx = torch.from_numpy(rs.randint(0, NR, 32 * 4 * 32)).cuda(); w = torch.softmax(torch.randn(32 * 4, 32, device="cuda"), -1)
                ref = F.embedding_bag(idx.view(-1, 32), gv, per_sample_weights=w.to(torch.bfloat16), mode="sum").view(-1, 4, D).sum(1)
                got = bag(Ls[0].fetch(idx), w, 32, 4, D)
                same = torch.equal(ref, got); ok &= same
                st = [layer_stats(L) for L in Ls]; svc.stop()
                for L in Ls:
                    L.close()
                bad = sum(s["errors"] + s["gpu_wait_timeouts"] for s in st)
                ok &= bad == 0
                print(pfmax, where, frac, "pf" if pf else "-", "bag_identical", same, st[0], flush=True)
print("ALL OK" if ok else "FAILED")
os.remove(path)
