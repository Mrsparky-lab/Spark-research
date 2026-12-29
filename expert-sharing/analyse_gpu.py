"""Phase-1 redundancy analysis of routed MoE experts (GPU / torch version).

Replaces analyse.py (numpy), which was too heavy for a small host. Self-contained
(run with `python -I`), checkpoints every stage to disk so that a killed run resumes.

Usage:
  python -I analyse_gpu.py --root DATA/w --ckpt DATA/ckpt --out RESULTS --layers 22 2 12 32 39

Stages per layer (each checkpointed):
  A[w]  for w in gate/up/down: naive similarity over all 384 experts, joint (shared) basis,
        compression curves for independent SVD, mean-base + delta SVD, joint basis, RTN.
  B     Hungarian neuron alignment (pairs, to-shared, aligned mean over a 128-expert subset),
        aligned-delta compression curves.
  C     output-space error on random inputs at matched bits/weight (factors really quantised).

Orientation: every projection is handled as a [I, H] = [2304, 5120] matrix
(gate = w1, up = w3, down = w2^T), so "neuron j" is row j of all three.
Weights are dequantised exactly (FP4 E2M1 x E8M0 per 1x32; values are exact in bf16).
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

H, I = 5120, 2304
MN = H * I
P = ("w1", "w3", "w2")
PN = {"w1": "gate", "w3": "up", "w2": "down"}
RANKS = [0, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304]
JRANKS = RANKS + [2560, 3072, 3584, 4096, 4608, 5120]
FQ_RANKS = [128, 256, 512, 768, 1024, 1536]       # ranks with measured factor quantisation
FQ_JRANKS = [512, 1024, 1536, 2048, 3072, 4096]
FBITS = (8, 4)                                      # measured factor bit-widths (16-bit ~ exact)
GROUP = 128                                         # RTN group size; fp16 scale + fp16 zero
ORIG_BPW = 4.25                                     # FP4 E2M1 + one 8-bit scale per 32
TORCH_GPU_FRACTION = float(os.environ.get("MOE_GPU_FRACTION", "0.2"))

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if torch.cuda.is_available() and not os.environ.get("FORCE_CPU"):
    DEV = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(TORCH_GPU_FRACTION)
else:
    DEV = torch.device("cpu")
    torch.set_num_threads(int(os.environ.get("MOE_THREADS", "12")))

FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
PAIR = torch.stack([FP4[torch.arange(256) & 0xF], FP4[torch.arange(256) >> 4]], 1).to(DEV)  # low nibble first


def _e4m3():
    lut = np.zeros(256, np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 15 and m == 7:
            lut[b] = np.nan
        elif e == 0:
            lut[b] = s * (m / 8.0) * 2.0 ** -6
        else:
            lut[b] = s * (1 + m / 8.0) * 2.0 ** (e - 7)
    return torch.from_numpy(lut).to(DEV)


E4M3 = _e4m3()
PF = None


def log(msg):
    line = time.strftime("%H:%M:%S") + " " + msg
    print(line, flush=True)


def e8m0(t):
    t = t.to(torch.int32)
    v = torch.exp2((t - 127).float())
    v[t == 255] = float("nan")
    return v


class Layer:
    def __init__(self, root, L):
        self.dir = os.path.join(root, f"L{L}")
        self.man = json.load(open(os.path.join(self.dir, "manifest.json")))
        self.pre = f"layers.{L}.ffn."
        self.L = L

    def complete(self):
        return sum(1 for k in self.man if k.startswith(self.pre)) >= 384 * 6 + 6

    def _raw(self, name):
        m = self.man[self.pre + name]
        a = np.fromfile(os.path.join(self.dir, m["file"]), dtype=np.uint8)
        return torch.from_numpy(a).to(DEV), m

    def expert(self, e, w):
        q, mq = self._raw(f"experts.{e}.{w}.weight")
        s, ms = self._raw(f"experts.{e}.{w}.scale")
        assert mq["dtype"] == "I8" and ms["dtype"] == "F8_E8M0"
        out, half = mq["shape"]
        v = PAIR[q.long()].reshape(out, half * 2)
        so, sg = ms["shape"]
        assert so == out and sg * 32 == half * 2
        return (v.view(out, sg, 32) * e8m0(s).view(out, sg, 1)).view(out, half * 2)

    def part(self, e, w):
        W = self.expert(e, w)
        return W.t().contiguous() if w == "w2" else W

    def parts(self, e):
        return tuple(self.part(e, w) for w in P)

    def shared(self, w):
        q, mq = self._raw(f"shared_experts.{w}.weight")
        s, ms = self._raw(f"shared_experts.{w}.scale")
        out, inn = mq["shape"]
        v = E4M3[q.long()].view(out, inn)
        bo, bi = ms["shape"]
        v = (v.view(bo, out // bo, bi, inn // bi) * e8m0(s).view(bo, 1, bi, 1)).reshape(out, inn)
        return v.t().contiguous() if w == "w2" else v

    def norm_weight(self):
        raw = np.fromfile(os.path.join(self.dir, "ffn_norm.weight.bin"), dtype=np.uint16)
        return torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32)).to(DEV)


# ---------------- helpers ----------------
def dist(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    return {"mean": float(x.mean()), "p5": float(np.percentile(x, 5)), "p50": float(np.percentile(x, 50)),
            "p95": float(np.percentile(x, 95)), "min": float(x.min()), "max": float(x.max()), "n": int(x.size)}


def fro(x):
    return float(torch.linalg.vector_norm(x.float()))


def cos(a, b):
    a, b = a.float().ravel(), b.float().ravel()
    return float(a @ b / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)))


def rtn(W, bits, group=GROUP):
    """Asymmetric round-to-nearest per group of `group` consecutive elements of the last dim
    (fp16 scale + fp16 zero => bits + 32/group bits per element)."""
    sh = W.shape
    X = W.reshape(-1, group).float()
    lo, hi = X.amin(1, keepdim=True), X.amax(1, keepdim=True)
    lv = 2 ** bits - 1
    sc = (hi - lo) / lv
    sc[sc == 0] = 1
    q = torch.clamp(torch.round((X - lo) / sc), 0, lv)
    return (q * sc + lo).reshape(sh)


def rtn_bpw(bits):
    return bits + 32 / GROUP


def tail_err(s, ranks, nW):
    s = s.double().cpu().numpy()
    e2 = np.concatenate([np.cumsum((s ** 2)[::-1])[::-1], [0.0]])
    return [float(math.sqrt(max(e2[min(r, len(s))], 0.0)) / nW) for r in ranks]


def svd_bpw(r, b):        # per-expert low-rank factors, b bits/element (+ group overhead if b < 16)
    eb = b if b >= 16 else rtn_bpw(b)
    return r * (I + H) * eb / MN


def joint_bpw(k, b):      # per-expert coefficients [I,k] + basis [H,k] shared by 384 experts
    eb = b if b >= 16 else rtn_bpw(b)
    return k * eb / H + H * k * eb / (384 * MN)


BASE_BPW = 16 / 384       # bf16 mean/base matrix amortised over 384 experts


def lowrank_q(U, S, Vh, r, b):
    """Rank-r reconstruction with factors A = U sqrt(S), B = sqrt(S) Vh quantised to b bits."""
    if r == 0:
        return torch.zeros(U.shape[0], Vh.shape[1], device=U.device)
    sq = S[:r].sqrt()
    A = U[:, :r] * sq
    B = sq[:, None] * Vh[:r]
    if b < 16:
        A = rtn(A.t().contiguous(), b).t()   # group along the long (I) dimension
        B = rtn(B, b)
    return A @ B


def swiglu(G, U, D, X, limit=10.0):
    """G, U, D all [I, H] (D = w2^T). X [T, H]."""
    g = torch.clamp(X @ G.t(), max=limit)
    u = torch.clamp(X @ U.t(), -limit, limit)
    return (torch.nn.functional.silu(g) * u) @ D


def match(A, B):
    """Align neurons of B to A (tuples of [I,H]). SwiGLU symmetries: permutation of neurons and
    a joint sign flip of (up row, down row). Returns perm p, signs s with B'[j] = s_j * B[p_j] on up/down."""
    Sg = A[0] @ B[0].t()
    Sud = A[1] @ B[1].t() + A[2] @ B[2].t()
    S = (Sg + Sud.abs()).double().cpu().numpy()
    r, c = linear_sum_assignment(-S)
    p = c[np.argsort(r)]
    pt = torch.from_numpy(p).to(DEV)
    s = torch.sign(Sud[torch.arange(len(p), device=DEV), pt])
    s[s == 0] = 1
    return p.astype(np.int16), s.cpu().numpy().astype(np.int8)


def apply(B, p, s):
    pt = torch.from_numpy(p.astype(np.int64)).to(DEV)
    st = torch.from_numpy(s.astype(np.float32)).to(DEV)[:, None]
    return B[0][pt], B[1][pt] * st, B[2][pt] * st


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def save_npy(arr, path):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def samples(L, E=384):
    rng = np.random.default_rng(1234 + L)
    perm = rng.permutation(E)
    return rng, perm[:128], perm[:32]   # S_align (128), S_eval (32, subset of S_align)


# ---------------- stage A: per projection ----------------
def stage_a(ly, w, ck, n_eval):
    out = os.path.join(ck, f"A_{w}.json")
    if os.path.exists(out):
        return
    t0 = time.time()
    E = 384
    _, S_align, S_eval = samples(ly.L)
    S_eval = S_eval[:n_eval]
    sh = ly.shared(w)
    X = torch.empty((E, MN), dtype=torch.bfloat16, device=DEV)   # exact for FP4 x 2^k values
    acc = torch.zeros((I, H), dtype=torch.float64, device=DEV)
    gram = torch.zeros((H, H), dtype=torch.float32, device=DEV)
    norms, cos_sh = np.zeros(E), np.zeros(E)
    for e in range(E):
        B = ly.part(e, w)
        X[e] = B.reshape(-1).to(torch.bfloat16)
        acc += B
        norms[e] = fro(B)
        cos_sh[e] = cos(B, sh)
        gram += B.t() @ B
    total = acc
    mean = (acc / E).float()
    cos_loo, res_loo = np.zeros(E), np.zeros(E)
    for e in range(E):
        B = X[e].view(I, H).float()
        M = ((total - B) / (E - 1)).float()
        cos_loo[e] = cos(B, M)
        res_loo[e] = fro(B - M) / norms[e]
    # full pairwise cosine 384x384
    G = torch.zeros((E, E), dtype=torch.float64, device=DEV)
    step = 1 << 19
    for c0 in range(0, MN, step):
        Y = X[:, c0:c0 + step].float()
        G += (Y @ Y.t()).double()
    d = torch.sqrt(torch.diag(G))
    C = (G / (d[:, None] * d[None, :])).cpu().numpy()
    iu = np.triu_indices(E, 1)
    Cn = C.copy(); np.fill_diagonal(Cn, -np.inf)
    nn_cos = Cn.max(1)
    np.fill_diagonal(Cn, 0)
    nn_abs = np.abs(Cn).max(1)
    save_npy(C.astype(np.float32), os.path.join(ck, f"pairwise_cos_{w}.npy"))
    # rank of the stacked experts' energy explained by the top singular vectors of the mean
    del X, G
    torch.cuda.empty_cache() if DEV.type == "cuda" else None
    # joint (shared) input-side basis: eigenvectors of sum_e W_e^T W_e  (Sub-MoE-style shared basis)
    ev, V = torch.linalg.eigh(gram.double().cpu())
    ev, V = ev.flip(0), V.flip(1)
    spec = torch.sqrt(torch.clamp(ev, min=0)).numpy()
    tot_e = float(ev.clamp(min=0).sum())
    cum = np.cumsum(np.clip(ev.numpy(), 0, None)) / tot_e
    Vd = V.float().to(DEV)
    save_npy(V.float().numpy(), os.path.join(ck, f"basis_{w}.npy"))
    save_npy(mean.cpu().numpy(), os.path.join(ck, f"mean_{w}.npy"))
    del gram, V
    R = {"layer": ly.L, "proj": PN[w], "n_experts": E,
         "expert_fro_norm": dist(norms), "shared_fro_norm": fro(sh), "mean_fro_norm": fro(mean),
         "cos_to_shared": dist(cos_sh), "cos_to_loo_mean": dist(cos_loo),
         "rel_resid_vs_loo_mean": dist(res_loo),
         "pairwise_cos": dist(C[iu]), "pairwise_abs_cos": dist(np.abs(C[iu])),
         "nearest_neighbour_cos": dist(nn_cos), "nearest_neighbour_abs_cos": dist(nn_abs),
         "joint_gram_energy_frac_at_k": {str(k): float(cum[k - 1]) for k in (16, 64, 256, 1024, 2048, 2304, 3072, 4096, 5120)},
         "joint_gram_sv": {str(k): float(spec[k - 1]) for k in (1, 16, 64, 256, 1024, 2304, 4096, 5120)},
         "t_pass1_s": time.time() - t0}
    log(f"L{ly.L} {PN[w]} A: naive done ({time.time()-t0:.0f}s) cos_loo={cos_loo.mean():.4f} pair|cos|={np.abs(C[iu]).mean():.4f}")
    # ---- compression curves on S_eval ----
    cur = {k: [] for k in ("indep", "delta_mean384", "joint_basis")}
    meas = []
    for idx, e in enumerate(S_eval):
        B = ly.part(int(e), w)
        nW = fro(B)
        M = ((total - B) / (E - 1)).float()
        D = B - M
        U1, S1, V1 = torch.linalg.svd(B, full_matrices=False)
        U2, S2, V2 = torch.linalg.svd(D, full_matrices=False)
        cur["indep"].append(tail_err(S1, RANKS, nW))
        cur["delta_mean384"].append(tail_err(S2, RANKS, nW))
        proj = B @ Vd
        capt = torch.cat([torch.zeros(1, device=DEV, dtype=torch.float64), torch.cumsum((proj.double() ** 2).sum(0), 0)])
        cur["joint_basis"].append([float(math.sqrt(max(nW ** 2 - float(capt[min(k, H)]), 0.0)) / nW) for k in JRANKS])
        m = {"expert": int(e), "rel_delta_norm": fro(D) / nW}
        for b in (2, 3, 4):
            m[f"rtn{b}_W"] = fro(rtn(B, b) - B) / nW
            m[f"rtn{b}_delta_mean384"] = fro(rtn(D, b) - D) / nW
        for b in FBITS:
            for r in FQ_RANKS:
                m[f"indep_r{r}_b{b}"] = fro(lowrank_q(U1, S1, V1, r, b) - B) / nW
                m[f"delta384_r{r}_b{b}"] = fro(lowrank_q(U2, S2, V2, r, b) - D) / nW
            for k in FQ_JRANKS:
                Vk = Vd[:, :k]
                Cf = B @ Vk
                Vq = rtn(Vk.t().contiguous(), b).t()   # basis rows grouped along H
                Cq = rtn(Cf, b)                         # coefficients grouped along k
                m[f"joint_k{k}_b{b}"] = fro(Cq @ Vq.t() - B) / nW
        meas.append(m)
        del U1, S1, V1, U2, S2, V2, proj
    R["S_eval"] = [int(x) for x in S_eval]
    R["curves_ranks"] = RANKS
    R["curves_joint_ranks"] = JRANKS
    R["curves_rel_fro_err_mean"] = {k: np.mean(np.array(v), 0).tolist() for k, v in cur.items()}
    R["measured"] = {k: dist([r[k] for r in meas]) for k in meas[0] if k != "expert"}
    R["t_total_s"] = time.time() - t0
    save_json(R, out)
    log(f"L{ly.L} {PN[w]} A: done ({time.time()-t0:.0f}s)")


# ---------------- stage B: alignment ----------------
def stage_b(ly, ck, n_eval, n_pairs):
    out = os.path.join(ck, "B.json")
    if os.path.exists(out):
        return
    t0 = time.time()
    rng, S_align, S_eval = samples(ly.L)
    S_eval = S_eval[:n_eval]
    part_p = os.path.join(ck, "B_partial.json")
    st = json.load(open(part_p)) if os.path.exists(part_p) else {}
    # pairs
    if "pairs" not in st:
        prng = np.random.default_rng(99 + ly.L)
        hp = []
        for k in range(n_pairs):
            i, j = prng.choice(S_align, 2, replace=False)
            A, B = ly.parts(int(i)), ly.parts(int(j))
            ts = time.time()
            p, s = match(A, B)
            Bp = apply(B, p, s)
            row = {"pair": [int(i), int(j)], "lsa_s": time.time() - ts}
            for t, nm in enumerate(("gate", "up", "down")):
                row[nm + "_before"] = cos(A[t], B[t]); row[nm + "_after"] = cos(A[t], Bp[t])
            cat = lambda Z: torch.cat([z.reshape(-1) for z in Z])
            row["all_before"] = cos(cat(A), cat(B)); row["all_after"] = cos(cat(A), cat(Bp))
            # residual energy of B' vs A after alignment (how close the pair becomes)
            row["rel_diff_before"] = fro(cat(B) - cat(A)) / fro(cat(B))
            row["rel_diff_after"] = fro(cat(Bp) - cat(A)) / fro(cat(B))
            hp.append(row)
        g = torch.Generator(device="cpu").manual_seed(7)
        nl = []
        for _ in range(2):
            A0 = tuple(torch.randn(I, H, generator=g).to(DEV) for _ in range(3))
            B0 = tuple(torch.randn(I, H, generator=g).to(DEV) for _ in range(3))
            p0, s0 = match(A0, B0); B0p = apply(B0, p0, s0)
            nl.append(float(np.mean([cos(A0[t], B0p[t]) for t in range(3)])))
            del A0, B0, B0p
        shp = tuple(ly.shared(w) for w in P)
        to_sh = []
        for e in S_eval[:8]:
            B = ly.parts(int(e)); p, s = match(shp, B); Bp = apply(B, p, s)
            to_sh.append({nm: [cos(shp[t], B[t]), cos(shp[t], Bp[t])] for t, nm in enumerate(("gate", "up", "down"))})
        st["pairs"] = hp
        st["null_gaussian_after"] = nl
        st["to_shared"] = to_sh
        save_json(st, part_p)
        log(f"L{ly.L} B: pairs done all_after mean {np.mean([r['all_after'] for r in hp]):.4f} null {np.mean(nl):.4f}")
    # aligned mean over S_align, 2 iterations; perms checkpointed
    perms_p = os.path.join(ck, "perms.npz")
    perms = dict(np.load(perms_p)) if os.path.exists(perms_p) else {}
    ref = ly.parts(int(S_align[0]))
    for it in range(2):
        acc = [torch.zeros((I, H), dtype=torch.float32, device=DEV) for _ in range(3)]
        for n, e in enumerate(S_align):
            kp, ks = f"p{it}_{int(e)}", f"s{it}_{int(e)}"
            B = ly.parts(int(e))
            if kp not in perms:
                p, s = match(ref, B)
                perms[kp], perms[ks] = p, s
                if n % 16 == 15:
                    np.savez(perms_p + ".tmp.npz", **perms); os.replace(perms_p + ".tmp.npz", perms_p)
            Bp = apply(B, perms[kp], perms[ks])
            for t in range(3):
                acc[t] += Bp[t]
        np.savez(perms_p + ".tmp.npz", **perms); os.replace(perms_p + ".tmp.npz", perms_p)
        ref = tuple(x / len(S_align) for x in acc)
        log(f"L{ly.L} B: aligned-mean iteration {it+1} done ({time.time()-t0:.0f}s)")
    amean = ref
    for t, w in enumerate(P):
        save_npy(amean[t].cpu().numpy(), os.path.join(ck, f"amean_{w}.npy"))
    usum = [torch.zeros((I, H), dtype=torch.float32, device=DEV) for _ in range(3)]
    for e in S_align:
        B = ly.parts(int(e))
        for t in range(3):
            usum[t] += B[t]
    na = len(S_align)
    # aligned-mean convergence: fraction of S_align experts whose final perm changed vs iteration 0
    changed = float(np.mean([np.mean(perms[f"p0_{int(e)}"] != perms[f"p1_{int(e)}"]) for e in S_align]))
    cur = {PN[w]: {"delta_mean_sub": [], "delta_aligned_mean_sub": []} for w in P}
    meas = {PN[w]: [] for w in P}
    for e in S_eval:
        B = ly.parts(int(e))
        Bp = apply(B, perms[f"p1_{int(e)}"], perms[f"s1_{int(e)}"])
        for t, w in enumerate(P):
            nm = PN[w]
            W = B[t]; nW = fro(W)
            Ms = (usum[t] - W) / (na - 1)
            Ma = (amean[t] * na - Bp[t]) / (na - 1)
            D2, D3 = W - Ms, Bp[t] - Ma
            U3, S3, V3 = torch.linalg.svd(D3, full_matrices=False)
            S2 = torch.linalg.svdvals(D2)
            cur[nm]["delta_mean_sub"].append(tail_err(S2, RANKS, nW))
            cur[nm]["delta_aligned_mean_sub"].append(tail_err(S3, RANKS, nW))
            m = {"rel_delta_mean_sub": fro(D2) / nW, "rel_delta_aligned_mean_sub": fro(D3) / nW,
                 "cos_to_mean_sub": cos(W, Ms), "cos_to_aligned_mean_sub": cos(Bp[t], Ma)}
            for b in (2, 3, 4):
                m[f"rtn{b}_delta_aligned"] = fro(rtn(D3, b) - D3) / nW
            for b in FBITS:
                for r in FQ_RANKS:
                    m[f"aligned_delta_r{r}_b{b}"] = fro(lowrank_q(U3, S3, V3, r, b) - D3) / nW
            meas[nm].append(m)
            del U3, S3, V3
    R = {"layer": ly.L, "S_align_n": na, "S_eval": [int(x) for x in S_eval],
         "hungarian_pairs": {"pairs": st["pairs"],
                             "summary": {k: dist([r[k] for r in st["pairs"]]) for k in st["pairs"][0] if k != "pair"},
                             "null_random_gaussian_after": st["null_gaussian_after"],
                             "to_shared_before_after": st["to_shared"]},
         "aligned_mean_perm_change_iter0_to_1": changed,
         "curves_ranks": RANKS,
         "curves_rel_fro_err_mean": {nm: {k: np.mean(np.array(v), 0).tolist() for k, v in d.items()} for nm, d in cur.items()},
         "measured": {nm: {k: dist([r[k] for r in v]) for k in v[0]} for nm, v in meas.items()},
         "t_total_s": time.time() - t0}
    save_json(R, out)
    log(f"L{ly.L} B: done ({time.time()-t0:.0f}s)")


# ---------------- stage C: output space ----------------
def configs():
    """Variants at matched storage (bits/weight, relative to the FP4 checkpoint's 4.25)."""
    cf = []
    for T in (2.0, 3.0):
        for b in FBITS:
            r = int(round(T * MN / ((I + H) * rtn_bpw(b))))
            cf.append(("indep_svd", T, b, min(r, I)))
            r2 = int(round((T - BASE_BPW) * MN / ((I + H) * rtn_bpw(b))))
            cf.append(("aligned_delta_svd", T, b, min(r2, I)))
            cf.append(("mean384_delta_svd", T, b, min(r2, I)))
            k = int(round(T / (rtn_bpw(b) * (1 / H + H / (384 * MN)))))
            cf.append(("joint_basis", T, b, min(k, H)))
    return cf


def stage_c(ly, ck, n_out, n_tok):
    out = os.path.join(ck, "C.json")
    if os.path.exists(out):
        return
    t0 = time.time()
    _, S_align, S_eval = samples(ly.L)
    na = len(S_align)
    perms = dict(np.load(os.path.join(ck, "perms.npz")))
    amean = [torch.from_numpy(np.load(os.path.join(ck, f"amean_{w}.npy"))).to(DEV) for w in P]
    mean384 = [torch.from_numpy(np.load(os.path.join(ck, f"mean_{w}.npy"))).to(DEV) for w in P]
    basis = [torch.from_numpy(np.load(os.path.join(ck, f"basis_{w}.npy"))).to(DEV) for w in P]
    nw = ly.norm_weight()
    gx = torch.Generator(device="cpu").manual_seed(99)
    X = torch.randn(n_tok, H, generator=gx).to(DEV) * nw[None, :]
    rows = []
    for e in S_eval[:n_out]:
        e = int(e)
        B = ly.parts(e)
        Bp = apply(B, perms[f"p1_{e}"], perms[f"s1_{e}"])
        Y = swiglu(*B, X); nY = fro(Y)
        row = {"expert": e, "y_rms": float(Y.pow(2).mean().sqrt()),
               "gate_preact_rms": float((X @ B[0].t()).pow(2).mean().sqrt()),
               "gate_preact_frac_clamped": float(((X @ B[0].t()) > 10).float().mean())}

        def rec(name, Z, bpw):
            Yz = swiglu(*Z, X)
            row[name] = {"bpw": bpw, "out_rel_err": fro(Yz - Y) / nY,
                         "w_rel_err": [fro(Z[t] - (B[t] if Z is not None else 0)) / fro(B[t]) for t in range(3)]}

        for b in (2, 3, 4):
            rec(f"rtn{b}_W", [rtn(B[t], b) for t in range(3)], rtn_bpw(b))
            # aligned base + quantised delta: compare in aligned order (output is permutation invariant)
            Ma = [(amean[t] * na - Bp[t]) / (na - 1) for t in range(3)]
            Z = [Ma[t] + rtn(Bp[t] - Ma[t], b) for t in range(3)]
            Yz = swiglu(*Z, X)
            row[f"rtn{b}_aligned_delta"] = {"bpw": rtn_bpw(b) + BASE_BPW, "out_rel_err": fro(Yz - Y) / nY,
                                            "w_rel_err": [fro(Z[t] - Bp[t]) / fro(Bp[t]) for t in range(3)]}
        svd_cache = {}
        for kind, T, b, r in configs():
            Z = []
            for t, w in enumerate(P):
                if kind == "indep_svd":
                    key = ("i", t)
                    if key not in svd_cache:
                        svd_cache[key] = torch.linalg.svd(B[t], full_matrices=False)
                    Z.append(lowrank_q(*svd_cache[key], r, b))
                    ref = B[t]
                elif kind == "aligned_delta_svd":
                    Ma = (amean[t] * na - Bp[t]) / (na - 1)
                    key = ("a", t)
                    if key not in svd_cache:
                        svd_cache[key] = torch.linalg.svd(Bp[t] - Ma, full_matrices=False)
                    Z.append(Ma + lowrank_q(*svd_cache[key], r, b))
                elif kind == "mean384_delta_svd":
                    M = (mean384[t] * 384 - B[t]) / 383
                    key = ("m", t)
                    if key not in svd_cache:
                        svd_cache[key] = torch.linalg.svd(B[t] - M, full_matrices=False)
                    Z.append(M + lowrank_q(*svd_cache[key], r, b))
                else:
                    Vk = basis[t][:, :r]
                    Vq = rtn(Vk.t().contiguous(), b).t()
                    Cq = rtn(B[t] @ Vk, b)
                    Z.append(Cq @ Vq.t())
            refs = Bp if kind == "aligned_delta_svd" else B
            Yz = swiglu(*Z, X)
            bpw = (joint_bpw(r, b) if kind == "joint_basis" else svd_bpw(r, b) + (BASE_BPW if "delta" in kind else 0))
            row[f"{kind}_T{T:g}_b{b}"] = {"rank": r, "factor_bits": b, "bpw": bpw, "out_rel_err": fro(Yz - Y) / nY,
                                          "w_rel_err": [fro(Z[t] - refs[t]) / fro(refs[t]) for t in range(3)]}
        del svd_cache
        rows.append(row)
        log(f"L{ly.L} C: expert {e} done ({time.time()-t0:.0f}s)")
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    summ = {k: {"bpw": rows[0][k]["bpw"], "rank": rows[0][k].get("rank"),
                "out_rel_err": dist([r[k]["out_rel_err"] for r in rows]),
                "w_rel_err_mean": float(np.mean([np.mean(r[k]["w_rel_err"]) for r in rows]))} for k in keys}
    R = {"layer": ly.L, "n_tokens": n_tok,
         "assumption": ("x = ffn_norm.weight * z, z ~ N(0, I) (RMSNorm output has unit RMS before the gain); "
                        "SwiGLU with clamp limit 10 (gate max 10, up in [-10, 10]); routing weight not applied; "
                        "factor/coefficient quantisation is real RTN (group 128, fp16 scale+zero); base matrix in bf16 amortised over 384 experts"),
         "y_rms": dist([r["y_rms"] for r in rows]), "gate_preact_rms": dist([r["gate_preact_rms"] for r in rows]),
         "gate_preact_frac_clamped": dist([r["gate_preact_frac_clamped"] for r in rows]),
         "summary": summ, "rows": rows, "t_total_s": time.time() - t0}
    save_json(R, out)
    log(f"L{ly.L} C: done ({time.time()-t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--n-eval", type=int, default=32)
    ap.add_argument("--n-pairs", type=int, default=48)
    ap.add_argument("--n-out", type=int, default=8)
    ap.add_argument("--n-tok", type=int, default=1024)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log(f"device {DEV} torch {torch.__version__}")
    pending = False
    for L in a.layers:
        if os.path.exists(os.path.join(a.out, f"L{L}.json")):
            continue
        ly = Layer(a.root, L)
        if not ly.complete():
            log(f"L{L}: weights incomplete, skipping for now"); pending = True; continue
        ck = os.path.join(a.ckpt, f"L{L}")
        os.makedirs(ck, exist_ok=True)
        for w in P:
            stage_a(ly, w, ck, a.n_eval)
        stage_b(ly, ck, a.n_eval, a.n_pairs)
        stage_c(ly, ck, a.n_out, a.n_tok)
        R = {"layer": L, "device": str(DEV), "torch": torch.__version__,
             "A": {PN[w]: json.load(open(os.path.join(ck, f"A_{w}.json"))) for w in P},
             "B": json.load(open(os.path.join(ck, "B.json"))),
             "C": json.load(open(os.path.join(ck, "C.json")))}
        save_json(R, os.path.join(a.out, f"L{L}.json"))
        log(f"L{L}: ALL DONE")
    sys.exit(3 if pending else 0)


if __name__ == "__main__":
    main()
