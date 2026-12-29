"""Part 3c: seed-generated weights vs stronger post-training quantisers at 2.0-2.6 bits/weight (model A of Part 3).

Methods (all applied to the linear layers only; embeddings, positions and norms stay BF16, as in 3b):
  rtn       3b's baseline: asymmetric round-to-nearest, FP16 scale + b-bit zero per group of g, clip search.
  hqq       HQQ-style (Badri & Shaji 2023): same grid, zero point optimised by half-quadratic splitting with an
            lp (p=0.7) error, data-free. Zero kept in FP16, so bits/weight = b + 32/g.
  gptq      GPTQ-style (Frantar et al. 2022): error-compensated rounding with a Hessian from calibration
            activations (TinyStories *train* split), layers quantised in order, each layer's Hessian taken on
            inputs produced by the already-quantised earlier layers. Group params (with the same clip search)
            computed per group of g columns from the error-updated weights. Bits as rtn.
  seed      3b's SeedLM-style code (16-bit seed + P 4-bit coeffs + 4-bit exponent per block of C weights).
  seedgptq  the same seed code, but used inside the GPTQ loop: each block of C input columns is seed-coded for
            all rows at once, then the Hessian-weighted error is pushed onto the remaining columns
            (block OBS update, as in GPTVQ). Gives the seed code the same calibration data as gptq.
  seedres   2-bit RTN (group g) plus a seed-coded residual (W - RTN(W)) with its own (C, P).
            Bits = RTN bits + (20 + 4P)/C.
Validation: the same 24 x 128 x 256-token slice as Part 3 / 3b. Calibration: 128 x 256 train-split tokens.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=os.path.expanduser("~/p3c/A/ckpt.pt"))
p.add_argument("--data", default=os.path.expanduser("~/small-models-data/tok"))
p.add_argument("--out", default="results_3c.json")
p.add_argument("--calib_seqs", type=int, default=128)
p.add_argument("--only", default="", help="comma list of run names to run (default all)")
p.add_argument("--smoke", type=int, default=0)
args = p.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
RES = json.load(open(args.out)) if os.path.exists(args.out) else {}


def save():
    tmp = args.out + ".tmp"; json.dump(RES, open(tmp, "w"), indent=1); os.replace(tmp, args.out)


data_val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
data_tr = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
CTX, EB, BS = 256, 24, 128
val_offs = np.random.RandomState(0).randint(0, len(data_val) - CTX - 1, (EB, BS))
VAL = [torch.from_numpy(np.stack([data_val[o:o + CTX + 1].astype(np.int64) for o in offs])) for offs in val_offs]
cal_offs = np.random.RandomState(11).randint(0, len(data_tr) - CTX - 1, args.calib_seqs)
CAL = torch.from_numpy(np.stack([data_tr[o:o + CTX].astype(np.int64) for o in cal_offs])).to(dev)
LIN = ("qkv", "o", "fc1", "fc2")


def forward(sd, idx, cap=None):
    """Part 3 dense forward. cap=(block, name): return the input of that linear instead of logits."""
    d = sd["tok.weight"].shape[1]; L = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    x = sd["tok.weight"][idx] + sd["pos.weight"][: idx.shape[1]]
    B, T, _ = x.shape; h = d // 64
    for i in range(L):
        pre = f"blocks.{i}."
        z = F.rms_norm(x, (d,), sd[pre + "n1.g"], 1e-6)
        if cap == (i, "qkv"):
            return z
        q, k, v = F.linear(z, sd[pre + "qkv.weight"]).split(d, -1)
        q, k, v = (t.view(B, T, h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d)
        if cap == (i, "o"):
            return a
        x = x + F.linear(a, sd[pre + "o.weight"])
        z = F.rms_norm(x, (d,), sd[pre + "n2.g"], 1e-6)
        if cap == (i, "fc1"):
            return z
        g = F.gelu(F.linear(z, sd[pre + "fc1.weight"]))
        if cap == (i, "fc2"):
            return g
        x = x + F.linear(g, sd[pre + "fc2.weight"])
    return F.linear(F.rms_norm(x, (d,), sd["nf.g"], 1e-6), sd["tok.weight"])


@torch.no_grad()
def val_loss(sd):
    sdg = {k: v.to(dev, torch.float32) for k, v in sd.items()}
    tot = 0.0; nb = 4 if args.smoke else EB
    for b in VAL[:nb]:
        b = b.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = forward(sdg, b[:, :-1])
        tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1)).item()
    return tot / nb


A = {k.replace("_orig_mod.", ""): v.float() for k, v in torch.load(args.ckpt, map_location="cpu").items()}
KEYS = [k for k in A if k.startswith("blocks.") and k.split(".")[2] in LIN]
KEYS.sort(key=lambda k: (int(k.split(".")[1]), LIN.index(k.split(".")[2])))  # forward order
NW = sum(A[k].numel() for k in KEYS)
RES["n_linear_weights"] = NW; RES["calibration"] = dict(split="train", seqs=args.calib_seqs, ctx=CTX, seed=11)


def record(name, bits, sd, extra=None):
    t0 = time.time(); vl = val_loss(sd)
    r = dict(bits_per_weight=bits, val_loss=vl, ppl=math.exp(vl), eval_s=time.time() - t0)
    r["rel_mse_linear"] = float(np.mean([((sd[k] - A[k]).pow(2).sum() / A[k].pow(2).sum()).item() for k in KEYS]))
    if extra:
        r.update(extra)
    RES.setdefault("runs", {})[name] = r; save()
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


def want(name):
    if name in RES.get("runs", {}):
        return False
    return not args.only or name in args.only.split(",")


# ------------------------------------------------------------------ grid quantisers
RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6)


def grid_params(x, b):
    """x: (n, g) groups -> per-group (scale, zero) with the 3b clip search (min squared error)."""
    best = None
    for r in RATIOS:
        mx, mn = x.amax(1, keepdim=True) * r, x.amin(1, keepdim=True) * r
        sc = ((mx - mn) / (2 ** b - 1)).clamp(min=1e-8).half().float()
        z = (-mn / sc).round().clamp(0, 2 ** b - 1)
        y = (((x / sc).round() + z).clamp(0, 2 ** b - 1) - z) * sc
        e = (y - x).pow(2).sum(1, keepdim=True)
        if best is None:
            best = [sc, z, e]
        else:
            m = e < best[2]; best[0] = torch.where(m, sc, best[0]); best[1] = torch.where(m, z, best[1]); best[2] = torch.minimum(e, best[2])
    return best[0], best[1]


def qdq(x, sc, z, b):
    return (((x / sc).round() + z).clamp(0, 2 ** b - 1) - z) * sc


def rtn(w, b, g):
    x = w.to(dev).reshape(-1, g); sc, z = grid_params(x, b)
    return qdq(x, sc, z, b).reshape(w.shape)


def hqq(w, b, g, iters=20, p_norm=0.7, beta=10.0, kappa=1.01, clip_init=False):
    """HQQ zero-point optimisation (half-quadratic, lp shrinkage); scale from min/max (or from the 3b clip
    search if clip_init), zero kept in FP16."""
    x = w.to(dev).reshape(-1, g)
    if clip_init:
        sc, z = grid_params(x, b)
    else:
        mx, mn = x.amax(1, keepdim=True), x.amin(1, keepdim=True)
        sc = ((mx - mn) / (2 ** b - 1)).clamp(min=1e-8).half().float()
        z = -mn / sc
    best_e = None
    for _ in range(iters):
        q = (x / sc + z).round().clamp(0, 2 ** b - 1)
        y = (q - z) * sc
        r = x - y
        e = torch.sign(r) * F.relu(r.abs() - (1.0 / beta) * r.abs().clamp(min=1e-8).pow(p_norm - 1))
        z = (q - (x - e) / sc).mean(1, keepdim=True)
        beta *= kappa
        err = (x - ((x / sc + z).round().clamp(0, 2 ** b - 1) - z) * sc).pow(2).sum()
        if best_e is not None and err > best_e:
            break
        best_e, best_z = err, z.clone()
    z = best_z.half().float()
    return (((x / sc + z).round().clamp(0, 2 ** b - 1) - z) * sc).reshape(w.shape)


# ------------------------------------------------------------------ seed code (3b), split into basis + encoder
def lfsr_bases(C, P):
    S = 2 ** 16 - 1
    s = np.arange(1, S + 1, dtype=np.uint32)
    vals = np.empty((S, C * P), np.float32)
    for j in range(C * P):
        lsb = s & 1; s = s >> 1; s = np.where(lsb == 1, s ^ 0xB400, s)
        vals[:, j] = s.astype(np.float32) / 32768.0 - 1.0
    return torch.from_numpy(vals.reshape(S, C, P))


class SeedCode:
    def __init__(self, C, P):
        self.C, self.P = C, P
        U = lfsr_bases(C, P).to(dev); S = U.shape[0]; self.S = S; self.U = U
        self.G = torch.einsum("scp,scq->spq", U, U)
        Pinv = torch.linalg.solve(self.G, U.transpose(1, 2))
        self.Ucat = U.permute(1, 0, 2).reshape(C, S * P)
        self.Pcat = Pinv.permute(2, 0, 1).reshape(C, S * P)
        self.chunk = max(64, int(1.2e9 / (S * P * 4 * 3)))

    def emax(self, Wb):
        T0 = (Wb[:4096] @ self.Pcat).view(-1, self.S, self.P).abs().amax(-1)
        return int(torch.ceil(torch.log2(T0.max() / 7)).item())

    def encode(self, Wb, emax):
        """Wb: (N, C) blocks on GPU -> reconstruction (N, C). Same search as 3b."""
        S, P = self.S, self.P
        out = torch.empty_like(Wb)
        for n0 in range(0, Wb.shape[0], self.chunk):
            W = Wb[n0:n0 + self.chunk]; N = W.shape[0]
            Am = (W @ self.Ucat).view(N, S, P)
            T = (W @ self.Pcat).view(N, S, P)
            e = torch.ceil(torch.log2(T.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 7)).clamp(emax - 15, emax)
            sc = torch.exp2(e)
            Q = (T / sc).round_().clamp_(-8, 7).mul_(sc); del T
            quad = torch.einsum("nsp,spq->nsq", Q, self.G).mul_(Q).sum(-1)
            err = quad.sub_((Q * Am).sum(-1).mul_(2))
            bi = err.argmin(1)
            q = Q[torch.arange(N, device=dev), bi]
            out[n0:n0 + N] = torch.einsum("ncp,np->nc", self.U[bi], q)
            del Am, Q, quad, err
        return out

    def bits(self):
        return (16 + 4 * self.P + 4) / self.C


def seed_plain(w, sc_):
    Wb = w.to(dev).reshape(-1, sc_.C)
    return sc_.encode(Wb, sc_.emax(Wb)).reshape(w.shape)


# ------------------------------------------------------------------ calibration Hessians (sequential)
@torch.no_grad()
def hessian(sd_cur, key):
    i, name = int(key.split(".")[1]), key.split(".")[2]
    sdg = {k: v.to(dev) for k, v in sd_cur.items()}
    H = None; n = 0
    for j in range(0, CAL.shape[0], 16):
        x = forward(sdg, CAL[j:j + 16], cap=(i, name)).reshape(-1, A[key].shape[1]).float()
        H = x.T @ x if H is None else H + x.T @ x; n += x.shape[0]
    return H / n


def hinv_upper(H, damp=0.01):
    H = H.clone(); dead = torch.diag(H) == 0; H[dead, dead] = 1
    H += damp * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], device=dev)
    Hi = torch.cholesky_inverse(torch.linalg.cholesky(H))
    return torch.linalg.cholesky(Hi, upper=True)


def gptq(w, H, b, g):
    W = w.to(dev).clone(); Q = torch.zeros_like(W); Uh = hinv_upper(H); ncol = W.shape[1]
    for i1 in range(0, ncol, g):
        i2 = min(i1 + g, ncol); W1 = W[:, i1:i2].clone(); E1 = torch.zeros_like(W1); Hi1 = Uh[i1:i2, i1:i2]
        sc, z = grid_params(W1, b)  # one group = this block of g columns, per row
        for i in range(i2 - i1):
            wc = W1[:, i:i + 1]; q = qdq(wc, sc, z, b)
            Q[:, i1 + i] = q[:, 0]
            err = (wc - q) / Hi1[i, i]
            W1[:, i:] -= err @ Hi1[i:i + 1, i:]
            E1[:, i:i + 1] = err
        W[:, i2:] -= E1 @ Uh[i1:i2, i2:]
    return Q


def seed_gptq(w, H, sc_):
    """Block OBS: seed-code C columns (all rows) at once, push the weighted error onto later columns."""
    C = sc_.C; W = w.to(dev).clone(); Q = torch.zeros_like(W); Uh = hinv_upper(H); ncol = W.shape[1]
    emax = sc_.emax(w.to(dev).reshape(-1, C))
    for j in range(0, ncol, C):
        Wb = W[:, j:j + C]
        Qb = sc_.encode(Wb.contiguous(), emax)
        Q[:, j:j + C] = Qb
        E = torch.linalg.solve_triangular(Uh[j:j + C, j:j + C], (Wb - Qb), upper=True, left=False)  # (Wb-Qb) @ inv(U_bb)
        if j + C < ncol:
            W[:, j + C:] -= E @ Uh[j:j + C, j + C:]
    return Q


def gptq_seedres(w, H, b, g, sc_):
    """GPTQ with the seed-on-residual code as the quantiser: per block of C columns, b-bit grid (group g,
    params from the error-updated weights at the group start) + seed-coded residual, then block OBS update."""
    C = sc_.C; assert g % C == 0
    W = w.to(dev).clone(); Q = torch.zeros_like(W); Uh = hinv_upper(H); ncol = W.shape[1]
    w0 = w.to(dev); emax = sc_.emax((w0 - rtn(w0, b, g)).reshape(-1, C))
    for j in range(0, ncol, C):
        if j % g == 0:
            sc, z = grid_params(W[:, j:j + g], b)
        Wb = W[:, j:j + C]
        base = qdq(Wb, sc, z, b)
        Qb = base + sc_.encode((Wb - base).contiguous(), emax)
        Q[:, j:j + C] = Qb
        E = torch.linalg.solve_triangular(Uh[j:j + C, j:j + C], (Wb - Qb), upper=True, left=False)
        if j + C < ncol:
            W[:, j + C:] -= E @ Uh[j:j + C, j + C:]
    return Q


def run_sequential(name, bits, qfun, extra):
    """Quantise layers in forward order; each Hessian from the partially quantised model."""
    t0 = time.time(); sd = dict(A); keys = KEYS[:4] if args.smoke else KEYS
    for k in keys:
        H = hessian(sd, k)
        sd[k] = qfun(A[k], H).cpu()
    extra = dict(extra, encode_s=time.time() - t0)
    record(name, bits, sd, extra)


# ------------------------------------------------------------------ runs
if want("A_bf16"):
    record("A_bf16", 16.0, A)

for b, g in [(2, 128), (2, 64), (2, 32), (3, 128)]:
    nm = f"rtn_b{b}_g{g}"
    if want(nm):
        sd = dict(A); sd.update({k: rtn(A[k], b, g).cpu() for k in KEYS})
        record(nm, b + (16 + b) / g, sd, dict(method="RTN (3b baseline)", b=b, g=g))
    nm = f"hqq_b{b}_g{g}"
    if want(nm) and g >= 64:
        sd = dict(A); sd.update({k: hqq(A[k], b, g).cpu() for k in KEYS})
        record(nm, b + 32 / g, sd, dict(method="HQQ-style zero optimisation, FP16 scale + FP16 zero", b=b, g=g))
    nm = f"hqqclip_b{b}_g{g}"
    if want(nm) and g >= 64:
        sd = dict(A); sd.update({k: hqq(A[k], b, g, clip_init=True).cpu() for k in KEYS})
        record(nm, b + 32 / g, sd, dict(method="HQQ-style, scale/zero initialised from the RTN clip search", b=b, g=g))
    nm = f"gptq_b{b}_g{g}"
    if want(nm):
        run_sequential(nm, b + (16 + b) / g, lambda w, H, b=b, g=g: gptq(w, H, b, g),
                       dict(method="GPTQ-style, calibrated, FP16 scale + b-bit zero per group, clip search", b=b, g=g))

CODES = {}


def code(C, P):
    if (C, P) not in CODES:
        CODES.clear(); torch.cuda.empty_cache(); CODES[(C, P)] = SeedCode(C, P)
    return CODES[(C, P)]


for C, P in [(16, 3), (16, 4), (14, 3), (14, 4)]:
    nm = f"seedgptq_C{C}_P{P}"
    if want(nm):
        sc_ = code(C, P)
        run_sequential(nm, sc_.bits(), lambda w, H, sc_=sc_: seed_gptq(w, H, sc_),
                       dict(method="seed code inside GPTQ (block OBS update), calibrated", C=C, P=P))

# seed-on-residual: 2-bit RTN base + seed-coded residual
for g, C, P in [(128, 112, 1), (128, 112, 2), (128, 112, 4), (128, 64, 1), (128, 64, 2), (64, 112, 1), (64, 112, 2)]:
    nm = f"seedres_rtn2g{g}_C{C}_P{P}"
    if want(nm):
        sc_ = code(C, P); t0 = time.time(); sd = dict(A)
        for k in (KEYS[:2] if args.smoke else KEYS):
            base = rtn(A[k], 2, g); res = A[k].to(dev) - base
            sd[k] = (base + seed_plain(res, sc_)).cpu()
        bits = 2 + 18 / g + sc_.bits()
        record(nm, bits, sd, dict(method="2-bit RTN + seed-coded residual", g=g, C=C, P=P, encode_s=time.time() - t0,
                                  base_bits=2 + 18 / g, residual_bits=sc_.bits()))

for C, P in [(64, 1), (64, 2)]:
    nm = f"gptq_seedres_b2g128_C{C}_P{P}"
    if want(nm):
        sc_ = code(C, P)
        run_sequential(nm, 2 + 18 / 128 + sc_.bits(), lambda w, H, sc_=sc_: gptq_seedres(w, H, 2, 128, sc_),
                       dict(method="GPTQ-style with 2-bit grid + seed-coded residual as the quantiser", g=128, C=C, P=P))

# sanity: plain seed code reproduces 3b
nm = "seed_C14_P3"
if want(nm):
    sc_ = code(14, 3); sd = dict(A); sd.update({k: seed_plain(A[k], sc_).cpu() for k in KEYS})
    record(nm, sc_.bits(), sd, dict(method="3b seed code (reproduction)", C=14, P=3))
print("DONE", flush=True)
