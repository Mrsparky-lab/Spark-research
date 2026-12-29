"""Part 3b: seed-generated weights (SeedLM-style post-training compression) on the Part 3 dense model A.

Each block of C consecutive weights (along a row of a linear layer) is replaced by
    w_hat = U(seed) @ (q * 2^e)
where U(seed) is a C x P matrix of pseudo-random numbers regenerated from a K-bit seed, q are P signed 4-bit
integers (-8..7) and e is a 4-bit per-block exponent (relative to one per-tensor maximum exponent).
Storage per block: K + 4P + 4 bits. The encoder tries all 2^K - 1 seeds on the GPU and keeps the one whose
*quantised* least-squares fit has the lowest squared error (as in SeedLM, Shafipour et al. 2024, arXiv:2410.10714).

Generators: 'lfsr' = 16-bit Galois LFSR (taps 0xB400), each state mapped to [-1, 1) and every state used
in turn (the seed is the start state, as in SeedLM); 'hash' = a counter-based integer hash (splitmix-style).

Baselines at matched bits: round-to-nearest group quantisation (asymmetric, FP16 scale + b-bit zero point
per group of g weights, per-group clipping search over 9 ratios), and post-training absmean ternary.
Embeddings, positions and norms stay BF16 in every variant (as in Part 3). Validation: the same 24 x 128 x 256
token slice as Part 3 (np.random.RandomState(0)), BF16 autocast.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=os.path.expanduser("~/small-models-runs/A/ckpt.pt"))
p.add_argument("--tern_ckpt", default=os.path.expanduser("~/small-models-runs/B/ckpt.pt"))
p.add_argument("--data", default=os.path.expanduser("~/small-models-data/tok"))
p.add_argument("--out", default="results.json")
p.add_argument("--configs", default="lfsr:16:8:3,lfsr:16:8:2,lfsr:16:8:4,hash:16:8:3,lfsr:16:14:4,lfsr:16:14:3,lfsr:16:16:4,lfsr:16:16:3,lfsr:16:32:8")
p.add_argument("--gen_test", type=int, default=1, help="compare lfsr vs hash on a weight sample first")
p.add_argument("--smoke", type=int, default=0)
args = p.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False  # exact FP32 in the search
RES = json.load(open(args.out)) if os.path.exists(args.out) else {}


def save():
    tmp = args.out + ".tmp"; json.dump(RES, open(tmp, "w"), indent=1); os.replace(tmp, args.out)


# ------------------------------------------------------------------ model (Part 3 dense forward)
data_val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
CTX, EB, BS = 256, 24, 128
val_offs = np.random.RandomState(0).randint(0, len(data_val) - CTX - 1, (EB, BS))
VAL = [torch.from_numpy(np.stack([data_val[o:o + CTX + 1].astype(np.int64) for o in offs])) for offs in val_offs]
LIN = ("qkv", "o", "fc1", "fc2")


def forward(sd, idx, tern=False):
    d = sd["tok.weight"].shape[1]; L = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    x = sd["tok.weight"][idx] + sd["pos.weight"][: idx.shape[1]]
    B, T, _ = x.shape; h = d // 64

    def lin(x, w):
        if tern:  # B's forward: 8-bit per-token absmax activations + absmean ternary weights
            s = 127.0 / x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
            x = (x * s).round().clamp(-128, 127) / s
            sc = w.abs().mean().clamp(min=1e-5); w = (w / sc).round().clamp(-1, 1) * sc
        return F.linear(x, w)
    for i in range(L):
        pre = f"blocks.{i}."
        q, k, v = lin(F.rms_norm(x, (d,), sd[pre + "n1.g"], 1e-6), sd[pre + "qkv.weight"]).split(d, -1)
        q, k, v = (t.view(B, T, h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + lin(a.transpose(1, 2).reshape(B, T, d), sd[pre + "o.weight"])
        x = x + lin(F.gelu(lin(F.rms_norm(x, (d,), sd[pre + "n2.g"], 1e-6), sd[pre + "fc1.weight"])), sd[pre + "fc2.weight"])
    return F.linear(F.rms_norm(x, (d,), sd["nf.g"], 1e-6), sd["tok.weight"])


@torch.no_grad()
def val_loss(sd, tern=False):
    sdg = {k: v.to(dev, torch.float32) for k, v in sd.items()}
    tot = 0.0
    nb = 4 if args.smoke else EB
    for b in VAL[:nb]:
        b = b.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = forward(sdg, b[:, :-1], tern)
        tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1)).item()
    return tot / nb


def lin_keys(sd):
    return [k for k in sd if k.startswith("blocks.") and k.split(".")[2] in LIN]


def strip(sd):
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


A = strip(torch.load(args.ckpt, map_location="cpu"))
A = {k: v.float() for k, v in A.items()}
KEYS = lin_keys(A)
NW = sum(A[k].numel() for k in KEYS)
RES["n_linear_weights"] = NW


def record(name, bits, sd, extra=None, tern=False):
    t0 = time.time(); vl = val_loss(sd, tern)
    r = dict(bits_per_weight=bits, val_loss=vl, ppl=math.exp(vl), eval_s=time.time() - t0)
    rel = [((sd[k] - A[k]).pow(2).sum() / A[k].pow(2).sum()).item() for k in KEYS] if not tern else None
    if rel is not None:
        r["rel_mse_linear"] = float(np.mean(rel))
    if extra:
        r.update(extra)
    RES.setdefault("runs", {})[name] = r; save()
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


# ------------------------------------------------------------------ reference points
if "A_bf16" not in RES.get("runs", {}):
    record("A_bf16", 16.0, A)
if os.path.exists(args.tern_ckpt) and "B_ternary_trained" not in RES.get("runs", {}):
    Bsd = {k: v.float() for k, v in strip(torch.load(args.tern_ckpt, map_location="cpu")).items()}
    record("B_ternary_trained", 1.6, Bsd, dict(note="Part 3 model B, trained with ternary QAT, B's own forward (8-bit acts)"), tern=True)
    del Bsd


# ------------------------------------------------------------------ RTN group quantisation
def rtn(w, b, g):
    o, i = w.shape
    x = w.to(dev).reshape(-1, g)
    best = None; besterr = None
    for r in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6):
        mx, mn = x.amax(1, keepdim=True) * r, x.amin(1, keepdim=True) * r
        sc = ((mx - mn) / (2 ** b - 1)).clamp(min=1e-8).half().float()
        z = (-mn / sc).round().clamp(0, 2 ** b - 1)
        q = ((x / sc).round() + z).clamp(0, 2 ** b - 1)
        y = (q - z) * sc
        e = (y - x).pow(2).sum(1)
        if best is None:
            best, besterr = y, e
        else:
            m = e < besterr; best[m] = y[m]; besterr = torch.minimum(e, besterr)
    return best.reshape(o, i).cpu()


for b, g in [(4, 128), (4, 32), (3, 128), (3, 64), (3, 32), (2, 128), (2, 64), (2, 32), (2, 16)]:
    name = f"rtn_b{b}_g{g}"
    if name in RES.get("runs", {}):
        continue
    sd = dict(A); sd.update({k: rtn(A[k], b, g) for k in KEYS})
    record(name, b + (16 + b) / g, sd, dict(method="RTN asym, FP16 scale + b-bit zero per group, clip search", b=b, g=g))
if "ptq_ternary_absmean" not in RES.get("runs", {}):
    sd = dict(A)
    for k in KEYS:
        s = A[k].abs().mean(); sd[k] = (A[k] / s).round().clamp(-1, 1) * s
    record("ptq_ternary_absmean", 1.6, sd, dict(method="post-training absmean ternary, per-tensor scale (B's quantiser, no training)"))
    sd = dict(A)
    for k in KEYS:  # per-row absmean ternary with FP16 row scale (slightly more bits)
        w = A[k]; s = w.abs().mean(1, keepdim=True); sd[k] = (w / s).round().clamp(-1, 1) * s
    record("ptq_ternary_rowscale", 1.6 + 16 / 448, sd, dict(method="post-training absmean ternary, per-row FP16 scale"))


# ------------------------------------------------------------------ seed bases
def lfsr_bases(K, C, P):
    assert K == 16
    S = 2 ** K - 1
    s = np.arange(1, S + 1, dtype=np.uint32)
    vals = np.empty((S, C * P), np.float32)
    for j in range(C * P):
        lsb = s & 1; s = s >> 1; s = np.where(lsb == 1, s ^ 0xB400, s)
        vals[:, j] = s.astype(np.float32) / 32768.0 - 1.0
    return torch.from_numpy(vals.reshape(S, C, P))


def hash_bases(K, C, P):
    S = 2 ** K - 1
    x = (torch.arange(1, S + 1, dtype=torch.int64)[:, None] * 1000003 + torch.arange(C * P)[None, :] * 7919) & 0xFFFFFFFF
    for m in (0x7FEB352D, 0x846CA68B):
        x = x ^ (x >> 16); x = (x * m) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    return ((x.float() / 2 ** 32) * 2 - 1).reshape(S, C, P)


def encode_tensor(w, U, C, P, chunk):
    """w: (o, i) -> reconstructed w_hat (o, i), plus stats."""
    S = U.shape[0]
    Ug = U.to(dev)
    G = torch.einsum("scp,scq->spq", Ug, Ug)                      # (S,P,P)
    Pinv = torch.linalg.solve(G, Ug.transpose(1, 2))               # (S,P,C)
    Ucat = Ug.permute(1, 0, 2).reshape(C, S * P)                   # A = W @ Ucat -> U^T w
    Pcat = Pinv.permute(2, 0, 1).reshape(C, S * P)                 # T = W @ Pcat -> LS coeffs
    Wb = w.to(dev).reshape(-1, C)
    # per-tensor max exponent: largest LS coefficient over all seeds on the first 4,096 blocks (C must divide the row length)
    T0 = (Wb[:4096] @ Pcat).view(-1, S, P).abs().amax(-1)
    emax = int(torch.ceil(torch.log2(T0.max() / 7)).item()); del T0
    out = torch.empty_like(Wb); seeds = torch.empty(Wb.shape[0], dtype=torch.int64, device=dev); clamped = 0
    for n0 in range(0, Wb.shape[0], chunk):
        W = Wb[n0:n0 + chunk]; N = W.shape[0]
        Am = (W @ Ucat).view(N, S, P)
        T = (W @ Pcat).view(N, S, P)
        e = torch.ceil(torch.log2(T.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 7)).clamp(emax - 15, emax)
        sc = torch.exp2(e)
        Q = (T / sc).round_().clamp_(-8, 7).mul_(sc)
        del T
        quad = torch.einsum("nsp,spq->nsq", Q, G).mul_(Q).sum(-1)
        err = quad.sub_((Q * Am).sum(-1).mul_(2))                  # ||w||^2 omitted (constant per block)
        bi = err.argmin(1)
        q = Q[torch.arange(N, device=dev), bi]                     # (N,P)
        out[n0:n0 + N] = torch.einsum("ncp,np->nc", Ug[bi], q)
        seeds[n0:n0 + N] = bi
        del Am, Q, quad, err
    return out.reshape(w.shape).cpu(), seeds


def chunk_for(C, P, S):
    return max(64, int(1.2e9 / (S * P * 4 * 3)))


gens = {"lfsr": lfsr_bases, "hash": hash_bases}
if args.gen_test and "gen_test" not in RES:
    # reconstruction error of lfsr vs hash on 64k blocks of one tensor, C=8 P=3
    k = KEYS[len(KEYS) // 2]; w = A[k][:, :].reshape(-1)[: 8 * 65536].reshape(-1, 8)
    gt = {}
    for gname, fn in gens.items():
        U = fn(16, 8, 3)
        wh, _ = encode_tensor(w, U, 8, 3, chunk_for(8, 3, U.shape[0]))
        gt[gname] = ((wh - w).pow(2).sum() / w.pow(2).sum()).item()
        # also the 'best of 1 seed' (no search) to show what the search buys
        wh1, _ = encode_tensor(w, U[:1], 8, 3, 65536)
        gt[gname + "_seed1_only"] = ((wh1 - w).pow(2).sum() / w.pow(2).sum()).item()
    RES["gen_test"] = dict(tensor=k, blocks=65536, C=8, P=3, rel_mse=gt); save()
    print("gen_test", gt, flush=True)

for cfg in args.configs.split(","):
    gname, K, C, P = cfg.split(":"); K, C, P = int(K), int(C), int(P)
    name = f"seed_{gname}_K{K}_C{C}_P{P}"
    if name in RES.get("runs", {}):
        continue
    U = gens[gname](K, C, P)
    t0 = time.time(); sd = dict(A); seed_hist = []
    keys = KEYS[:2] if args.smoke else KEYS
    for k in keys:
        sd[k], s = encode_tensor(A[k], U, C, P, chunk_for(C, P, U.shape[0]))
        seed_hist.append(torch.bincount(s, minlength=U.shape[0]).cpu())
    enc_s = time.time() - t0
    h = torch.stack(seed_hist).sum(0).double(); pr = h[h > 0] / h.sum()
    bits = (K + 4 * P + 4) / C
    record(name, bits, sd, dict(method="SeedLM-style seed + 4-bit coeffs + 4-bit exponent", gen=gname, K=K, C=C, P=P,
                                encode_s=enc_s, seeds_used=int((h > 0).sum()), seed_entropy_bits=float(-(pr * pr.log2()).sum())))
print("DONE", flush=True)
