#!/usr/bin/env python3
"""Part 11b: GPTQ of chosen routed experts of Qwen3.8-Flash-Next into llama.cpp Q1_0 / Q3_K / Q4_0.

Same pipeline as Part 11 v2 (sequential: down-proj Hessian from the quantised gate/up of the same expert,
damp 0.3, every 8th token held out for error stats, activations from the dump of the Part 11 v1 model).
Formats (llama.cpp block types):
  q1_0 : 128 weights, fp16 d, 1 bit each, value +-d                     (1.125 bpw)
  q4_0 : 32 weights, fp16 d, value (q-8)*d, q 0..15                      (4.5 bpw)
  q3_k : 256 weights, fp16 d, 16 sub-blocks of 16 with 6-bit scale sc,  (3.4375 bpw)
         value d*(sc-32)*c, c in -4..3. Only for rows of 2560 (gate/up); down rows are 640 wide (not /256).
Jobs: --plan plan.json  {"L": {"q1_0": [experts], "q3_k": [experts], ...}}  q3_k means gate/up Q3_K + down Q4_0.
Out: L{L}.{fmt}.{gate|up|down}.bin (experts in ascending id order), L{L}.{fmt}.json (experts, errors), L{L}.done
"""
import argparse, json, os, sys, time
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dumps", required=True)
ap.add_argument("--plan", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="all")
ap.add_argument("--echunk", type=int, default=32)
ap.add_argument("--damp", type=float, default=0.3)
ap.add_argument("--holdout", type=int, default=8)
ap.add_argument("--gguf-py", required=True)
ap.add_argument("--selftest", action="store_true")
a = ap.parse_args()
sys.path.insert(0, a.gguf_py)
from gguf import GGUFReader, GGMLQuantizationType as QT

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
os.makedirs(a.out, exist_ok=True)

def open_split(first):
    n = int(first.split("-of-")[1][:5])
    files = [first.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, n + 1)]
    t = {}
    for f in files:
        for x in GGUFReader(f, "r").tensors:
            t[x.name] = x
    return t

def deq_q8(x, e0, e1):
    ne0, ne1, ne2 = [int(v) for v in x.shape]
    rb = ne0 // 32 * 34
    b = np.asarray(x.data).reshape(-1)[e0 * ne1 * rb:e1 * ne1 * rb].reshape(-1, 34)
    d = torch.from_numpy(b[:, :2].copy().view(np.float16).astype(np.float32)).to(dev)
    q = torch.from_numpy(b[:, 2:].copy().view(np.int8)).to(dev).float()
    return (q * d).reshape(e1 - e0, ne1, ne0)

# ---------------- grids ----------------
class Fmt:
    def __init__(self, name, gs, levels, signs, frange, sub=None):
        self.name, self.gs, self.levels, self.signs, self.frange, self.sub = name, gs, levels, signs, frange, sub
    def q(self, w, d):
        if self.name == "q1_0":
            return torch.where(w >= 0, d.abs(), -d.abs())
        lo, hi = self.levels
        return torch.clamp(torch.round(w / d), lo, hi) * d
Q1 = Fmt("q1_0", 128, None, (1.0,), (0.05, 0.9))
Q4 = Fmt("q4_0", 32, (-8, 7), (1.0, -1.0), (0.08, 0.2))
Q3 = Fmt("q3_k", 256, (-4, 3), (1.0, -1.0), (0.15, 0.4), sub=16)

def safe(d):
    return torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)

def choose(w, hd, f, nsteps=24):
    """w,hd [..., n] -> best scale [...,1] (fp16-rounded) for grid f, weighted squared error."""
    amax = w.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_e = best_d = None
    for s in f.signs:
        for fr in torch.linspace(f.frange[0], f.frange[1], nsteps).tolist():
            d = safe((s * amax * fr).half().float())
            e = ((w - f.q(w, d)) ** 2 * hd).sum(-1, keepdim=True)
            if best_e is None:
                best_e, best_d = e, d
            else:
                m = e < best_e
                best_e = torch.where(m, e, best_e); best_d = torch.where(m, d, best_d)
    return best_d

def choose_q3k(wg, hg):
    """wg,hg [E,R,256] -> (sub-scales effective [E,R,16], d fp16 [E,R], sc int [E,R,16])"""
    E, R, _ = wg.shape
    s = choose(wg.reshape(E, R, 16, 16), hg.reshape(E, R, 16, 16), Q3).squeeze(-1)  # [E,R,16]
    d = (s.abs().amax(-1) / 31.0).half().float()
    d = torch.where(d == 0, torch.full_like(d, 1e-7), d).half().float()
    sc = torch.clamp(torch.round(s / safe(d)[..., None]), -32, 31)
    eff = d[..., None] * sc
    return eff, d, sc

def gptq(W, H, f, mode, blocksize=128):
    """mode 'q1_0'|'q4_0'|'q3_k'. Returns Q [E,R,C] and side info list per group for packing."""
    E, R, C = W.shape
    gs = f.gs
    blocksize = max(blocksize, gs)
    W = W.clone(); H = H.clone()
    diag = torch.diagonal(H, dim1=1, dim2=2)
    dead = diag == 0
    hd = diag.clone().clamp_min(1e-8)
    idx = torch.arange(C, device=dev)
    H[:, idx, idx] += torch.where(dead, torch.ones_like(diag), torch.zeros_like(diag))
    W.masked_fill_(dead[:, None, :], 0.0)
    md = torch.diagonal(H, dim1=1, dim2=2).mean(-1)
    H[:, idx, idx] += a.damp * md[:, None]
    L, info = torch.linalg.cholesky_ex(H)
    if (info != 0).any():
        bad = info != 0
        H[bad] += (0.1 * md[bad])[:, None, None] * torch.eye(C, device=dev)
        L, info = torch.linalg.cholesky_ex(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    Q = torch.zeros_like(W)
    sub = f.sub or gs
    S = torch.zeros(E, R, C // sub, device=dev)      # effective scale per sub-block
    D = torch.zeros(E, R, C // gs, device=dev)       # q3_k super scale
    SC = torch.zeros(E, R, C // sub, device=dev)     # q3_k 6-bit scale (signed)
    for i1 in range(0, C, blocksize):
        i2 = min(i1 + blocksize, C)
        W1 = W[:, :, i1:i2].clone(); Err1 = torch.zeros_like(W1); Hinv1 = Hinv[:, i1:i2, i1:i2]
        for j in range(i2 - i1):
            col = i1 + j
            if col % gs == 0:
                g = col // gs
                wg = W1[:, :, j:j + gs]; hg = hd[:, None, col:col + gs].expand_as(wg)
                if mode == "q3_k":
                    eff, d, sc = choose_q3k(wg, hg)
                    S[:, :, g * 16:(g + 1) * 16] = eff; D[:, :, g] = d; SC[:, :, g * 16:(g + 1) * 16] = sc
                else:
                    S[:, :, g] = choose(wg, hg, f).squeeze(-1)
            d = safe(S[:, :, col // sub])
            w = W1[:, :, j]
            q = f.q(w, d)
            Q[:, :, col] = q
            err = (w - q) / Hinv1[:, j, j][:, None]
            W1[:, :, j:] -= err[:, :, None] * Hinv1[:, None, j, j:]
            Err1[:, :, j] = err
        W[:, :, i2:] -= torch.bmm(Err1, Hinv[:, i1:i2, i2:])
    return Q, S, D, SC

# ---------------- packers (return np.uint8 bytes, row-major over [E,R,C]) ----------------
def f16b(x):
    return x.half().cpu().numpy().view(np.uint8).reshape(-1, 2)

def pack_q1_0(Q, S):
    nb = Q.numel() // 128
    bits = (Q.reshape(nb, 128) > 0).to(torch.uint8).reshape(nb, 16, 8)
    qs = (bits * (2 ** torch.arange(8, device=dev, dtype=torch.uint8))).sum(-1).to(torch.uint8).cpu().numpy()
    d = S.reshape(-1).abs()
    return np.concatenate([f16b(d), qs], 1).tobytes()

def pack_q4_0(Q, S):
    nb = Q.numel() // 32
    d = S.reshape(-1, 1)
    u = (torch.clamp(torch.round(Q.reshape(nb, 32) / safe(d)), -8, 7) + 8).to(torch.uint8)
    qs = (u[:, :16] | (u[:, 16:] << 4)).cpu().numpy()
    return np.concatenate([f16b(d.reshape(-1)), qs], 1).tobytes()

def pack_q3_k(Q, S, D, SC):
    nb = Q.numel() // 256
    s = safe(S.reshape(nb, 16, 1))
    u = (torch.clamp(torch.round(Q.reshape(nb, 16, 16) / s), -4, 3) + 4).to(torch.int64).reshape(nb, 256)
    # element e = h*128 + j*32 + l
    u4 = u.reshape(nb, 2, 4, 32)  # [nb,h,j,l]
    low = u4 & 3; hb = u4 >> 2
    qs = torch.zeros(nb, 2, 32, dtype=torch.int64, device=dev)
    hm = torch.zeros(nb, 32, dtype=torch.int64, device=dev)
    for h in range(2):
        for j in range(4):
            qs[:, h] |= low[:, h, j] << (2 * j)
            hm |= hb[:, h, j] << (h * 4 + j)
    sc = (SC.reshape(nb, 16) + 32).to(torch.int64)  # 0..63
    scales = torch.zeros(nb, 12, dtype=torch.int64, device=dev)
    for k in range(16):
        l = sc[:, k]
        if k < 8:
            scales[:, k] |= l & 0xF
        else:
            scales[:, k - 8] |= (l & 0xF) << 4
        scales[:, k % 4 + 8] |= (l >> 4) << (2 * (k // 4))
    out = torch.cat([hm, qs.reshape(nb, 64), scales], 1).to(torch.uint8).cpu().numpy()
    return np.concatenate([out, f16b(D.reshape(-1))], 1).tobytes()

def selftest():
    from gguf import quants
    torch.manual_seed(0)
    W = torch.randn(4, 8, 2560, device=dev) * 0.02
    X = torch.randn(512, 2560, device=dev)
    H = (X.T @ X / 512)[None].expand(4, -1, -1).contiguous()
    for mode, f, qt in (("q1_0", Q1, None), ("q4_0", Q4, QT.Q4_0), ("q3_k", Q3, QT.Q3_K)):
        Q, S, D, SC = gptq(W, H, f, mode)
        if mode == "q1_0":
            b = np.frombuffer(pack_q1_0(Q, S), np.uint8).reshape(-1, 18)
            d = b[:, :2].copy().view(np.float16).astype(np.float32)
            bits = np.unpackbits(b[:, 2:], axis=1, bitorder="little")
            deq = np.where(bits == 1, d, -d).reshape(Q.shape)
        elif mode == "q4_0":
            deq = quants.dequantize(np.frombuffer(pack_q4_0(Q, S), np.uint8).reshape(32, -1), qt).reshape(Q.shape)
        else:
            deq = quants.dequantize(np.frombuffer(pack_q3_k(Q, S, D, SC), np.uint8).reshape(32, -1), qt).reshape(Q.shape)
        diff = np.abs(deq - Q.cpu().numpy()).max()
        rel = float(((X @ (W - Q).transpose(1, 2)) ** 2).sum() / ((X @ W.transpose(1, 2)) ** 2).sum())
        print(mode, "pack max |deq - Q|", diff, "rel out err", round(rel, 4), flush=True)
        assert diff < 1e-6 * max(1.0, float(Q.abs().max()) * 1e4), mode

if a.selftest:
    selftest(); sys.exit(0)

SRC = open_split(a.src)
plan = json.load(open(a.plan))
layers = sorted(int(k) for k in plan) if a.layers == "all" else [int(x) for x in a.layers.split(",")]

def load_dump(L):
    ids = np.fromfile(f"{a.dumps}/L{L}.ids", dtype=np.int32).reshape(-1, 10)
    x = np.fromfile(f"{a.dumps}/L{L}.x", dtype=np.float16).reshape(-1, 2560)[:ids.shape[0]]
    return torch.from_numpy(x.astype(np.float32)).to(dev), torch.from_numpy(ids.astype(np.int64)).to(dev)

FM = {"q1_0": (Q1, Q1, "q1_0", "q1_0"), "q4_0": (Q4, Q4, "q4_0", "q4_0"), "q3_k": (Q3, Q4, "q3_k", "q4_0")}
PACK = {"q1_0": lambda Q, S, D, SC: pack_q1_0(Q, S), "q4_0": lambda Q, S, D, SC: pack_q4_0(Q, S), "q3_k": pack_q3_k}

for L in layers:
    if os.path.exists(f"{a.out}/L{L}.done"):
        continue
    t0 = time.time()
    X, ids = load_dump(L)
    n_tok = X.shape[0]
    fe = ids.reshape(-1); ft = torch.arange(n_tok, device=dev).repeat_interleave(10)
    order = torch.argsort(fe, stable=True); se, st = fe[order], ft[order]
    counts = torch.bincount(se, minlength=512); starts = torch.cumsum(counts, 0) - counts
    names = {k: SRC[f"blk.{L}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down")}
    jobs = {fm: sorted(set(v)) for fm, v in plan[str(L)].items() if v}
    bufs = {fm: {k: [] for k in names} for fm in jobs}
    errs = {fm: {} for fm in jobs}
    for e0 in range(0, 512, a.echunk):
        e1 = min(e0 + a.echunk, 512)
        need = {fm: [e for e in ex if e0 <= e < e1] for fm, ex in jobs.items()}
        if not any(need.values()):
            continue
        Wg = deq_q8(names["gate"], e0, e1); Wu = deq_q8(names["up"], e0, e1); Wd = deq_q8(names["down"], e0, e1)
        Xc, Xv = {}, {}
        for e in range(e0, e1):
            Xe = X[st[starts[e]:starts[e] + counts[e]]]
            vm = torch.arange(Xe.shape[0], device=dev) % a.holdout == 0
            Xv[e], Xc[e] = Xe[vm], Xe[~vm]
        for fm, ex in need.items():
            if not ex:
                continue
            fgu, fdn, mgu, mdn = FM[fm]
            li = [e - e0 for e in ex]
            E = len(ex)
            Hx = torch.zeros(E, 2560, 2560, device=dev)
            for i, e in enumerate(ex):
                if Xc[e].shape[0]:
                    Hx[i] = Xc[e].T @ Xc[e] / Xc[e].shape[0]
                else:
                    Hx[i] = torch.eye(2560, device=dev)
            Qg, Sg, Dg, SCg = gptq(Wg[li], Hx, fgu, mgu)
            Qu, Su, Du, SCu = gptq(Wu[li], Hx, fgu, mgu)
            del Hx
            Hd = torch.zeros(E, 640, 640, device=dev)
            for i, e in enumerate(ex):
                if Xc[e].shape[0]:
                    h = torch.nn.functional.silu(Xc[e] @ Qg[i].T) * (Xc[e] @ Qu[i].T)
                    Hd[i] = h.T @ h / h.shape[0]
                else:
                    Hd[i] = torch.eye(640, device=dev)
            Qd, Sd, Dd, SCd = gptq(Wd[li], Hd, fdn, mdn)
            del Hd
            bufs[fm]["gate"].append(PACK[mgu](Qg, Sg, Dg, SCg)); bufs[fm]["up"].append(PACK[mgu](Qu, Su, Du, SCu))
            bufs[fm]["down"].append(PACK[mdn](Qd, Sd, Dd, SCd))
            for i, e in enumerate(ex):
                Xe = Xv[e]
                if Xe.shape[0] == 0:
                    continue
                hf = torch.nn.functional.silu(Xe @ Wg[li[i]].T) * (Xe @ Wu[li[i]].T)
                hq = torch.nn.functional.silu(Xe @ Qg[i].T) * (Xe @ Qu[i].T)
                yf = hf @ Wd[li[i]].T; yq = hq @ Qd[i].T
                errs[fm][e] = [float(((yf - yq) ** 2).sum()), float((yf ** 2).sum()), int(Xe.shape[0])]
            del Qg, Qu, Qd
        del Wg, Wu, Wd, Xc, Xv
        torch.cuda.empty_cache()
    for fm in jobs:
        for k in names:
            with open(f"{a.out}/L{L}.{fm}.{k}.bin", "wb") as fh:
                fh.write(b"".join(bufs[fm][k]))
        tot = [sum(v[0] for v in errs[fm].values()), sum(v[1] for v in errs[fm].values())]
        json.dump({"layer": L, "fmt": fm, "experts": jobs[fm], "err": {str(k): v for k, v in errs[fm].items()},
                   "rel_err_pooled": tot[0] / max(tot[1], 1e-30)}, open(f"{a.out}/L{L}.{fm}.json", "w"))
    open(f"{a.out}/L{L}.done", "w").write("ok")
    print(json.dumps({"layer": L, "sec": round(time.time() - t0, 1), **{fm: len(v) for fm, v in jobs.items()}}), flush=True)
    del X, ids
    torch.cuda.empty_cache()
