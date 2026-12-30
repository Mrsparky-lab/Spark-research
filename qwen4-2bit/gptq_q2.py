#!/usr/bin/env python3
"""Part 11c (from Part 11): GPTQ-style 2-bit quantisation of MoE routed experts (Qwen4-35B-A3B here) into llama.cpp Q2_0.

Q2_0 (llama.cpp): blocks of 64 weights along the input dim, one fp16 scale d, codes q in {0..3},
value = (q-1)*d, i.e. grid {-1,0,+1,+2}*d. d may be negative, so per block we pick the sign
that puts the long side of the grid on the heavier tail.

Inputs : expert weights from a Q8_0 GGUF (source), per-layer activation dumps (Lxx.x fp16 [N,2560],
         Lxx.ids int32 [N,10]) captured from the 4-bit reference model on calibration text.
Outputs: per-layer packed Q2_0 bytes for ffn_gate/up/down_exps (method gptq and rtn), plus stats json.
Optional: --sym-layers runs a simulated symmetric grid {+-0.5,+-1.5}*d (GPTQ) for the error comparison only,
          --ref-gguf dequantises another Q2_0 file's experts (e.g. GSQ) for the same error comparison.
"""
import argparse, glob, json, os, sys, time
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="first shard of source GGUF (Q8_0)")
ap.add_argument("--dumps", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="all")
ap.add_argument("--echunk", type=int, default=32)
ap.add_argument("--damp", type=float, default=0.01)
ap.add_argument("--sym-layers", default="")
ap.add_argument("--ref-gguf", default=None)
ap.add_argument("--max-tok", type=int, default=0)
ap.add_argument("--hidden", type=int, default=2560)
ap.add_argument("--topk", type=int, default=10)
ap.add_argument("--holdout", type=int, default=0, help="if >0, every k-th token per expert is held out of H and used for error stats")
ap.add_argument("--gguf-py", default=os.path.expanduser("~/p11/src/llama.cpp/gguf-py"))
a = ap.parse_args()
sys.path.insert(0, a.gguf_py)
from gguf import GGUFReader, GGMLQuantizationType as QT

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
os.makedirs(a.out, exist_ok=True)

def open_split(first):
    if "-00001-of-" in first:
        n = int(first.split("-of-")[1][:5])
        files = [first.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, n + 1)]
    else:
        files = [first]
    t = {}
    for f in files:
        r = GGUFReader(f, "r")
        for x in r.tensors:
            t[x.name] = x
    return t

SRC = open_split(a.src)
REF = {x.name: x for x in GGUFReader(a.ref_gguf, "r").tensors} if a.ref_gguf else None
nl = 1 + max(int(k.split(".")[1]) for k in SRC if k.startswith("blk.") and "ffn_down_exps" in k)
layers = list(range(nl)) if a.layers == "all" else (list(range(int(a.layers.split("-")[0]), int(a.layers.split("-")[1]) + 1)) if "-" in a.layers else [int(x) for x in a.layers.split(",")])
sym_layers = set(int(x) for x in a.sym_layers.split(",") if x)

def deq_expert_tensor(x, e0, e1):
    """return float32 torch [e1-e0, ne1, ne0] for experts e0..e1 of a 3d expert tensor."""
    ne0, ne1, ne2 = [int(v) for v in x.shape]
    raw = x.data
    tt = x.tensor_type
    if tt == QT.Q8_0:
        rb = ne0 // 32 * 34
        b = np.asarray(raw).reshape(-1)[e0 * ne1 * rb:e1 * ne1 * rb].reshape(-1, 34)
        d = torch.from_numpy(b[:, :2].copy().view(np.float16).astype(np.float32)).to(dev)
        q = torch.from_numpy(b[:, 2:].copy().view(np.int8)).to(dev).float()
        return (q * d).reshape(e1 - e0, ne1, ne0)
    if tt == QT.Q2_0:
        rb = ne0 // 64 * 18
        b = np.asarray(raw).reshape(-1)[e0 * ne1 * rb:e1 * ne1 * rb].reshape(-1, 18)
        d = torch.from_numpy(b[:, :2].copy().view(np.float16).astype(np.float32)).to(dev)
        qs = torch.from_numpy(b[:, 2:].copy()).to(dev).long()
        codes = torch.stack([(qs >> (2 * k)) & 3 for k in range(4)], -1).reshape(-1, 64)
        return ((codes.float() - 1) * d).reshape(e1 - e0, ne1, ne0)
    if tt in (QT.BF16, QT.F16, QT.F32):
        arr = np.asarray(raw)
        if tt == QT.BF16:
            arr = arr.reshape(-1).view(np.uint16)[e0 * ne1 * ne0:e1 * ne1 * ne0]
            t = torch.from_numpy(arr.astype(np.int32) << 16).view(torch.float32)
        else:
            t = torch.from_numpy(arr.reshape(-1)[e0 * ne1 * ne0:e1 * ne1 * ne0].astype(np.float32))
        return t.to(dev).reshape(e1 - e0, ne1, ne0)
    raise SystemExit(f"unsupported type {tt} for {x.name}")

GRID_Q2_0 = torch.tensor([-1.0, 0.0, 1.0, 2.0], device=dev)
GRID_SYM = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=dev)

def choose_scale(w, hd, grid):
    """w [..., 64] group, hd [..., 64] importance (diag H) -> best fp16-rounded scale per row ([...,1]).
    Q2_0 grid {-1,0,1,2}: search both signs; symmetric grid: positive only. 24 magnitudes each."""
    amax = w.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_err = None; best_d = None
    signs = (1.0, -1.0) if grid is GRID_Q2_0 else (1.0,)
    for s in signs:
        for f in torch.linspace(0.25, 0.85, 24).tolist():
            d = (s * amax * f).half().float()
            d = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
            q = quant_to_grid(w, d, grid)
            err = ((w - q) ** 2 * hd).sum(-1, keepdim=True)
            if best_err is None:
                best_err, best_d = err, d
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err); best_d = torch.where(m, d, best_d)
    return best_d

def quant_to_grid(w, d, grid):
    if grid is GRID_Q2_0:
        return torch.clamp(torch.round(w / d), -1, 2) * d
    # symmetric half-integer grid
    return (torch.clamp(torch.floor(w / d), -2, 1) + 0.5) * d

def codes_q2_0(w, d):
    return (torch.clamp(torch.round(w / d), -1, 2) + 1).to(torch.uint8)

def gptq(W, H, grid, blocksize=128, gs=64):
    """batched GPTQ. W [E,R,C] fp32 (modified copy), H [E,C,C]. Returns (Q, scales [E,R,C/gs], codes or None)."""
    E, R, C = W.shape
    W = W.clone()
    H = H.clone()
    diag = torch.diagonal(H, dim1=1, dim2=2)
    dead = diag == 0
    hd_full = diag.clone()
    idx = torch.arange(C, device=dev)
    H[:, idx, idx] += torch.where(dead, torch.ones_like(diag), torch.zeros_like(diag))
    W.masked_fill_(dead[:, None, :], 0.0)
    mean_diag = torch.diagonal(H, dim1=1, dim2=2).mean(-1)
    H[:, idx, idx] += a.damp * mean_diag[:, None]
    L, info = torch.linalg.cholesky_ex(H)
    bad = info != 0
    if bad.any():  # fall back to heavier damping
        H[bad] += (0.1 * mean_diag[bad])[:, None, None] * torch.eye(C, device=dev)
        L, info = torch.linalg.cholesky_ex(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    Q = torch.zeros_like(W)
    S = torch.zeros(E, R, C // gs, device=dev)
    hd = hd_full.clamp_min(1e-8)
    for i1 in range(0, C, blocksize):
        i2 = min(i1 + blocksize, C)
        W1 = W[:, :, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[:, i1:i2, i1:i2]
        for j in range(i2 - i1):
            col = i1 + j
            if col % gs == 0:
                g = col // gs
                # scale chosen on the current (error-updated) weights of the whole group
                assert j + gs <= W1.shape[2]
                wg = W1[:, :, j:j + gs]
                S[:, :, g] = choose_scale(wg, hd[:, None, col:col + gs], grid).squeeze(-1)
            d = S[:, :, col // gs]
            w = W1[:, :, j]
            q = quant_to_grid(w, d, grid)
            Q[:, :, col] = q
            err = (w - q) / Hinv1[:, j, j][:, None]
            W1[:, :, j:] -= err[:, :, None] * Hinv1[:, None, j, j:]
            Err1[:, :, j] = err
        W[:, :, i2:] -= torch.bmm(Err1, Hinv[:, i1:i2, i2:])
    return Q, S

def rtn(W, hd, grid, gs=64):
    E, R, C = W.shape
    Wg = W.reshape(E, R, C // gs, gs)
    d = choose_scale(Wg, hd.reshape(E, 1, C // gs, gs).expand(E, R, C // gs, gs), grid)
    return quant_to_grid(Wg, d, grid).reshape(E, R, C), d.squeeze(-1)

def pack_q2_0(Q, S, gs=64):
    """Q [E,R,C] values on grid*S, S [E,R,C/gs] -> bytes (E*R*C/64*18)."""
    E, R, C = Q.shape
    d = S.reshape(-1, 1)
    codes = codes_q2_0(Q.reshape(-1, gs), d.expand(-1, 1)).long()  # [nb,64]
    c4 = codes.reshape(-1, 16, 4)
    qs = (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).to(torch.uint8)
    dh = torch.from_numpy(d.half().cpu().numpy().view(np.uint8).reshape(-1, 2)).to(dev)
    blk = torch.cat([dh, qs], 1)  # [nb,18]
    return blk.cpu().numpy().tobytes()

def rel_err(X, Wt, Wq):
    """sum ||X W^T - X Wq^T||^2, sum ||X W^T||^2"""
    Y = X @ Wt.T; Yq = X @ Wq.T
    return float(((Y - Yq) ** 2).sum()), float((Y ** 2).sum())

def load_dump(L):
    x = np.fromfile(f"{a.dumps}/L{L}.x", dtype=np.float16)
    ids = np.fromfile(f"{a.dumps}/L{L}.ids", dtype=np.int32)
    k = a.topk
    n = ids.size // k
    x = x.reshape(-1, a.hidden)[:n]; ids = ids.reshape(n, k)
    if a.max_tok: x, ids = x[:a.max_tok], ids[:a.max_tok]
    return torch.from_numpy(x.astype(np.float32)).to(dev), torch.from_numpy(ids.astype(np.int64)).to(dev)

stats_all = {}
for L in layers:
    t0 = time.time()
    of = f"{a.out}/L{L}.done"
    if os.path.exists(of):
        continue
    X, ids = load_dump(L)
    n_tok = X.shape[0]
    flat_e = ids.reshape(-1)
    flat_t = torch.arange(n_tok, device=dev).repeat_interleave(ids.shape[1])
    order = torch.argsort(flat_e, stable=True)
    se, st = flat_e[order], flat_t[order]
    nE = int(SRC[f"blk.{L}.ffn_down_exps.weight"].shape[2])
    counts = torch.bincount(se, minlength=nE)
    starts = torch.cumsum(counts, 0) - counts
    names = {k: SRC[f"blk.{L}.ffn_{k}_exps.weight"] for k in ("gate", "up", "down")}
    outbuf = {m: {k: [] for k in names} for m in ("gptq", "rtn")}
    errs = {}  # method -> tensor -> [num, den]
    def acc(m, k, num, den):
        errs.setdefault(m, {}).setdefault(k, [0.0, 0.0]); errs[m][k][0] += num; errs[m][k][1] += den
    for e0 in range(0, nE, a.echunk):
        e1 = min(e0 + a.echunk, nE); E = e1 - e0
        Wg = deq_expert_tensor(names["gate"], e0, e1)  # [E,640,2560]
        Wu = deq_expert_tensor(names["up"], e0, e1)
        Wd = deq_expert_tensor(names["down"], e0, e1)  # [E,2560,640]
        C = Wg.shape[2]
        Hx = torch.zeros(E, C, C, device=dev)
        Xs = []; Xc = []
        for i, e in enumerate(range(e0, e1)):
            tk = st[starts[e]:starts[e] + counts[e]]
            Xe = X[tk]
            if a.holdout:
                vm = torch.arange(Xe.shape[0], device=dev) % a.holdout == 0
                Xv, Xe = Xe[vm], Xe[~vm]
            else:
                Xv = Xe
            Xs.append(Xv); Xc.append(Xe)
            if Xe.shape[0]:
                Hx[i] = Xe.T @ Xe / Xe.shape[0]
        hdx = torch.diagonal(Hx, dim1=1, dim2=2).clone()
        # zero-token experts: identity importance (plain MSE)
        empty = torch.tensor([x.shape[0] == 0 for x in Xc], device=dev)
        if empty.any():
            Hx[empty] = torch.eye(C, device=dev); hdx[empty] = 1.0
        res = {}
        for m in ("gptq", "rtn"):
            if m == "gptq":
                Qg, Sg = gptq(Wg, Hx, GRID_Q2_0); Qu, Su = gptq(Wu, Hx, GRID_Q2_0)
            else:
                Qg, Sg = rtn(Wg, hdx, GRID_Q2_0); Qu, Su = rtn(Wu, hdx, GRID_Q2_0)
            # down-proj inputs from the quantised gate/up (sequential GPTQ)
            Cd = Wd.shape[2]
            Hd = torch.zeros(E, Cd, Cd, device=dev)
            Hs = []
            for i in range(E):
                Xe = Xc[i]
                if Xe.shape[0]:
                    h = torch.nn.functional.silu(Xe @ Qg[i].T) * (Xe @ Qu[i].T)
                    Hd[i] = h.T @ h / h.shape[0]
                Xv = Xs[i]
                Hs.append(torch.nn.functional.silu(Xv @ Qg[i].T) * (Xv @ Qu[i].T) if Xv.shape[0] else None)
            hdd = torch.diagonal(Hd, dim1=1, dim2=2).clone()
            if empty.any():
                Hd[empty] = torch.eye(Cd, device=dev); hdd[empty] = 1.0
            if m == "gptq":
                Qd, Sd = gptq(Wd, Hd, GRID_Q2_0)
            else:
                Qd, Sd = rtn(Wd, hdd, GRID_Q2_0)
            outbuf[m]["gate"].append(pack_q2_0(Qg, Sg)); outbuf[m]["up"].append(pack_q2_0(Qu, Su)); outbuf[m]["down"].append(pack_q2_0(Qd, Sd))
            # proxy errors on calibration tokens (in-sample)
            for i in range(E):
                Xe = Xs[i]
                if Xe.shape[0] == 0: continue
                acc(m, "gate", *rel_err(Xe, Wg[i], Qg[i])); acc(m, "up", *rel_err(Xe, Wu[i], Qu[i]))
                # down error measured on the exact (unquantised) MLP input, end-to-end expert output
                hf = torch.nn.functional.silu(Xe @ Wg[i].T) * (Xe @ Wu[i].T)
                acc(m, "down", *rel_err(hf, Wd[i], Qd[i]))
                acc(m, "expert_out", float(((hf @ Wd[i].T - Hs[i] @ Qd[i].T) ** 2).sum()), float(((hf @ Wd[i].T) ** 2).sum()))
            del Qg, Qu, Qd, Hd
        if L in sym_layers:
            Qg, _ = gptq(Wg, Hx, GRID_SYM); Qu, _ = gptq(Wu, Hx, GRID_SYM)
            for i in range(E):
                Xe = Xs[i]
                if Xe.shape[0] == 0: continue
                acc("gptq_sym", "gate", *rel_err(Xe, Wg[i], Qg[i])); acc("gptq_sym", "up", *rel_err(Xe, Wu[i], Qu[i]))
            del Qg, Qu
        if REF is not None:
            Rg = deq_expert_tensor(REF[f"blk.{L}.ffn_gate_exps.weight"], e0, e1)
            Ru = deq_expert_tensor(REF[f"blk.{L}.ffn_up_exps.weight"], e0, e1)
            Rd = deq_expert_tensor(REF[f"blk.{L}.ffn_down_exps.weight"], e0, e1)
            for i in range(E):
                Xe = Xs[i]
                if Xe.shape[0] == 0: continue
                acc("ref", "gate", *rel_err(Xe, Wg[i], Rg[i])); acc("ref", "up", *rel_err(Xe, Wu[i], Ru[i]))
                hf = torch.nn.functional.silu(Xe @ Wg[i].T) * (Xe @ Wu[i].T)
                hq = torch.nn.functional.silu(Xe @ Rg[i].T) * (Xe @ Ru[i].T)
                acc("ref", "down", *rel_err(hf, Wd[i], Rd[i]))
                acc("ref", "expert_out", float(((hf @ Wd[i].T - hq @ Rd[i].T) ** 2).sum()), float(((hf @ Wd[i].T) ** 2).sum()))
            del Rg, Ru, Rd
        del Wg, Wu, Wd, Hx, Xs, Xc
        torch.cuda.empty_cache()
    for m in outbuf:
        for k in outbuf[m]:
            b = b"".join(outbuf[m][k])
            with open(f"{a.out}/L{L}.{m}.{k}.q2_0", "wb") as fh:
                fh.write(b)
    c = counts.cpu().numpy()
    st_ = {"layer": L, "tokens": n_tok, "sec": round(time.time() - t0, 1),
           "experts_zero_tok": int((c == 0).sum()), "experts_lt16_tok": int((c < 16).sum()),
           "experts_lt64_tok": int((c < 64).sum()), "tok_per_expert_median": float(np.median(c)),
           "tok_per_expert_min": int(c.min()), "tok_per_expert_max": int(c.max()),
           "rel_err": {m: {k: v[0] / max(v[1], 1e-30) for k, v in d.items()} for m, d in errs.items()}}
    json.dump(st_, open(f"{a.out}/L{L}.stats.json", "w"))
    open(of, "w").write("ok")
    print(json.dumps(st_), flush=True)
    del X, ids
    torch.cuda.empty_cache()
