"""Small decoder-only transformer on TinyStories, four linear-layer variants.

  dense    : ordinary linear layers, BF16 autocast (variant A)
  ternary  : BitNet b1.58-style QAT. Latent FP32 weights; forward uses absmean
             ternary weights {-1,0,+1} * one per-tensor scale and 8-bit
             per-token absmax activations; straight-through estimator.
             (variants B and C)
  supermask: edge-popup. Weights are fixed signed constants (+/- Kaiming std,
             signs from a seed) and never trained; each weight has a trained
             score and the forward keeps the top-k (k=50%) per layer.
             (variant D)

In every variant the token embedding (tied with the output head), the learned
position embedding and the RMSNorm gains are ordinary trained BF16/FP32
parameters. Only the transformer linear layers (attention q/k/v/o and MLP)
change. Storage numbers in the summary count both parts separately.

Part 3d adds --emb_bits: the tied token embedding/output head and the position
embedding are fake-quantised during training (symmetric absmax, one scale per
group of --emb_group values along the width, straight-through estimator), so
the evaluated model is the one that would be stored at that bit width.

Part 3e adds two 2-bit (4-level) QAT variants, otherwise identical to ternary
(same 8-bit activations, STE, FP32 latent weights, one scale per tensor):
  quat_sym : levels {-1.5,-0.5,+0.5,+1.5} * s  (ParetoQ's SEQ-style balanced
             grid without zero), s = 1.25 * mean|w|
  quat_asym: levels {-1, 0, +1, +2} * s  (zero kept, one extra positive level),
             s = 1.31 * mean|w|
The multipliers are the MSE-optimal ones for a Gaussian weight distribution
(fixed, not learned). Stored as 4 codes per byte (exactly 2.0 bits) + scale.

Usage: python -I train.py --name A --variant dense --layers 8 --dim 448 ...
"""
import argparse
import json
import lzma
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--variant", choices=["dense", "ternary", "supermask", "quat_sym", "quat_asym"], required=True)
p.add_argument("--layers", type=int, default=8)
p.add_argument("--dim", type=int, default=448)
p.add_argument("--head_dim", type=int, default=64)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--tokens", type=float, default=100e6, help="training token budget")
p.add_argument("--lr", type=float, default=1e-3, help="peak LR for linear layers / scores")
p.add_argument("--emb_lr", type=float, default=None, help="peak LR for embeddings+norms (default = lr)")
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--warmup", type=float, default=0.02)
p.add_argument("--k", type=float, default=0.5, help="supermask keep fraction")
p.add_argument("--eval_every", type=float, default=4e6, help="tokens between evals")
p.add_argument("--eval_batches", type=int, default=24)
p.add_argument("--data", default=os.path.expanduser("~/small-models-data/tok"))
p.add_argument("--out", default=os.path.expanduser("~/small-models-runs"))
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--compile", type=int, default=1)
p.add_argument("--max_minutes", type=float, default=40)
p.add_argument("--emb_bits", type=int, default=0, help="Part 3d: fake-quantise token/position embeddings (and tied head) to this many bits; 0 = off")
p.add_argument("--emb_group", type=int, default=64)
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
out = os.path.join(args.out, args.name)
os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(args.data, "meta.json")))
V = meta["vocab"]
train_data = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
val_data = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")


# ---------------------------------------------------------------- linear layers
class STEMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, k):
        flat = scores.abs().flatten()
        j = int((1 - k) * flat.numel())
        thr = flat.kthvalue(max(j, 1)).values
        return (scores.abs() > thr).to(scores.dtype)

    @staticmethod
    def backward(ctx, g):
        return g, None


def quat_codes(w):
    """Part 3e: returns (levels, scale); levels are the 4 grid values as floats."""
    am = w.abs().mean().clamp(min=1e-5)
    if args.variant == "quat_sym":
        s = 1.25 * am
        return (torch.floor(w / s).clamp(-2, 1) + 0.5), s
    s = 1.31 * am
    return (w / s).round().clamp(-1, 2), s


class Lin(nn.Module):
    def __init__(self, i, o, variant, k=0.5):
        super().__init__()
        self.variant, self.k = variant, k
        if variant == "supermask":
            std = math.sqrt(2.0 / i) / math.sqrt(k)  # signed Kaiming constant, scaled for k
            sign = torch.randint(0, 2, (o, i)).float() * 2 - 1
            self.register_buffer("w", sign * std)
            self.scores = nn.Parameter(torch.empty(o, i))
            nn.init.kaiming_uniform_(self.scores, a=math.sqrt(5))
        else:
            self.weight = nn.Parameter(torch.empty(o, i))
            nn.init.normal_(self.weight, std=0.02)

    def eff_weight(self):
        if self.variant == "supermask":
            return self.w * STEMask.apply(self.scores, self.k)
        if self.variant == "ternary":
            w = self.weight
            s = w.abs().mean().clamp(min=1e-5)
            wq = (w / s).round().clamp(-1, 1) * s
            return w + (wq - w).detach()
        if self.variant in ("quat_sym", "quat_asym"):
            w = self.weight
            wq = quat_codes(w)
            wq = wq[0] * wq[1]
            return w + (wq - w).detach()
        return self.weight

    def forward(self, x):
        if self.variant in ("ternary", "quat_sym", "quat_asym"):
            s = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
            xq = (x * s).round().clamp(-128, 127) / s
            x = x + (xq - x).detach()
        return F.linear(x, self.eff_weight())


def fq_emb(w):
    """Symmetric group-wise fake quantisation (Part 3d): int(emb_bits) codes, one scale per emb_group values of a row."""
    if not args.emb_bits:
        return w
    qmax = 2 ** (args.emb_bits - 1) - 1
    r, c = w.shape
    wg = w.view(r, c // args.emb_group, args.emb_group)
    s = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
    wq = ((wg / s).round().clamp(-qmax - 1, qmax) * s).view(r, c)
    return w + (wq - w).detach()


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.g, 1e-6)


class Block(nn.Module):
    def __init__(self, d, hd, variant, k):
        super().__init__()
        self.h = d // hd
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = Lin(d, 3 * d, variant, k)
        self.o = Lin(d, d, variant, k)
        self.fc1 = Lin(d, 4 * d, variant, k)
        self.fc2 = Lin(4 * d, d, variant, k)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, C))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        d = args.dim
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(args.ctx, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)
        self.blocks = nn.ModuleList([Block(d, args.head_dim, args.variant, args.k) for _ in range(args.layers)])
        self.nf = RMSNorm(d)

    def forward(self, idx, tgt=None):
        tw = fq_emb(self.tok.weight)
        x = F.embedding(idx, tw) + fq_emb(self.pos.weight)[: idx.shape[1]]
        for b in self.blocks:
            x = b(x)
        logits = F.linear(self.nf(x), tw)  # tied head
        if tgt is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, V), tgt.reshape(-1))


model = GPT().to(dev)
lin_mods = [m for m in model.modules() if isinstance(m, Lin)]
n_lin = sum(m.w.numel() if args.variant == "supermask" else m.weight.numel() for m in lin_mods)
lin_params = [p for n, p in model.named_parameters() if n.endswith((".scores",)) or (n.endswith(".weight") and ("qkv" in n or ".o." in n or "fc1" in n or "fc2" in n))]
lin_ids = {id(p) for p in lin_params}
other_params = [p for p in model.parameters() if id(p) not in lin_ids]
n_other = sum(p.numel() for p in other_params)
print(f"[{args.name}] linear-layer weights {n_lin/1e6:.2f}M, other (emb/pos/norm) {n_other/1e6:.2f}M", flush=True)

emb_lr = args.emb_lr or args.lr
opt = torch.optim.AdamW([
    {"params": lin_params, "lr": args.lr, "weight_decay": args.wd if args.variant != "supermask" else 0.0, "base": args.lr},
    {"params": other_params, "lr": emb_lr, "weight_decay": 0.0, "base": emb_lr},
], betas=(0.9, 0.95), fused=True)

step_tokens = args.batch * args.ctx
total_steps = int(args.tokens // step_tokens)
warm = max(1, int(args.warmup * total_steps))


def lr_mult(s):
    if s < warm:
        return (s + 1) / warm
    pr = (s - warm) / max(1, total_steps - warm)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr))


fwd = torch.compile(model) if args.compile else model
g = torch.Generator().manual_seed(args.seed)


def batch(data, gen=None, offs=None):
    if offs is None:
        offs = torch.randint(0, len(data) - args.ctx - 1, (args.batch,), generator=gen).numpy()
    x = np.stack([data[o:o + args.ctx + 1].astype(np.int64) for o in offs])
    t = torch.from_numpy(x).to(dev, non_blocking=True)
    return t[:, :-1], t[:, 1:]


val_offs = np.random.RandomState(0).randint(0, len(val_data) - args.ctx - 1, (args.eval_batches, args.batch))


@torch.no_grad()
def evaluate():
    model.eval()
    tot = 0.0
    for offs in val_offs:
        x, y = batch(val_data, offs=offs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += fwd(x, y).item()
    model.train()
    return tot / len(val_offs)


log = open(os.path.join(out, "log.jsonl"), "w")


def status(**kw):
    tmp = os.path.join(out, "status.json.tmp")
    json.dump(kw, open(tmp, "w"))
    os.replace(tmp, os.path.join(out, "status.json"))


t_start = time.time()
train_time = 0.0
next_eval = 0
tok_done = 0
last_val = None
nonfinite = 0
for step in range(total_steps):
    if tok_done >= next_eval:
        vl = evaluate()
        last_val = vl
        rec = dict(tokens=tok_done, wall=time.time() - t_start, train_time=train_time, val_loss=vl, ppl=math.exp(vl))
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"[{args.name}] tok {tok_done/1e6:.1f}M val {vl:.4f} ppl {math.exp(vl):.2f} wall {rec['wall']:.0f}s", flush=True)
        next_eval += args.eval_every
    if (time.time() - t_start) / 60 > args.max_minutes:
        print(f"[{args.name}] time cap hit at {tok_done/1e6:.1f}M tokens", flush=True)
        break
    torch.cuda.synchronize(); t0 = time.time()
    for gr in opt.param_groups:
        gr["lr"] = gr["base"] * lr_mult(step)
    x, y = batch(train_data, g)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = fwd(x, y)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); dt = time.time() - t0
    if step > 5:
        train_time += dt
    tok_done += step_tokens
    lv = loss.item()
    if not math.isfinite(lv):
        nonfinite += 1
    if step % 50 == 0:
        tps = tok_done / max(train_time, 1e-9) if step > 5 else 0
        log.write(json.dumps(dict(tokens=tok_done, wall=time.time() - t_start, train_loss=lv, grad_norm=gn.item(), tok_s=tps)) + "\n"); log.flush()
        status(name=args.name, tokens=tok_done, budget=total_steps * step_tokens, val_loss=last_val, train_loss=lv, tok_s=tps, state="running")

final = evaluate()
wall = time.time() - t_start
tps = tok_done / max(train_time, 1e-9)
log.write(json.dumps(dict(tokens=tok_done, wall=wall, train_time=train_time, val_loss=final, ppl=math.exp(final))) + "\n"); log.flush()
print(f"[{args.name}] FINAL val {final:.4f} ppl {math.exp(final):.2f} tok/s {tps:.0f} wall {wall:.0f}s", flush=True)

# ---------------------------------------------------------------- storage
with torch.no_grad():
    if args.variant == "dense":
        lin_bits = n_lin * 16
        blob = b"".join(m.weight.detach().to(torch.bfloat16).view(torch.int16).cpu().numpy().tobytes() for m in lin_mods)
        packed = len(blob)
        comp = len(lzma.compress(blob, preset=6))
        extra = {}
    elif args.variant == "ternary":
        trits, scales = [], []
        for m in lin_mods:
            s = m.weight.abs().mean().clamp(min=1e-5)
            trits.append(((m.weight / s).round().clamp(-1, 1) + 1).to(torch.uint8).flatten().cpu().numpy())
            scales.append(float(s))
        t = np.concatenate(trits)
        pad = (-t.size) % 5
        t5 = np.concatenate([t, np.zeros(pad, np.uint8)]).reshape(-1, 5).astype(np.uint16)
        b = (t5 * np.array([1, 3, 9, 27, 81], np.uint16)).sum(1).astype(np.uint8)  # 5 trits / byte
        packed = b.nbytes + 4 * len(scales)
        comp = len(lzma.compress(b.tobytes(), preset=6)) + 4 * len(scales)
        lin_bits = packed * 8
        frac = np.bincount(t, minlength=3) / t.size
        ent = float(-(frac[frac > 0] * np.log2(frac[frac > 0])).sum())
        extra = {"ternary_frac_neg_zero_pos": frac.round(4).tolist(), "entropy_bits_per_weight": ent}
    elif args.variant in ("quat_sym", "quat_asym"):
        codes, scales = [], []
        for m in lin_mods:
            lv, sc = quat_codes(m.weight)
            off = 1.5 if args.variant == "quat_sym" else 1.0
            codes.append((lv + off).round().to(torch.uint8).flatten().cpu().numpy())  # 0..3
            scales.append(float(sc))
        c = np.concatenate(codes)
        pad = (-c.size) % 4
        c4 = np.concatenate([c, np.zeros(pad, np.uint8)]).reshape(-1, 4)
        b = (c4[:, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)).astype(np.uint8)  # 4 codes / byte
        packed = b.nbytes + 4 * len(scales)
        comp = len(lzma.compress(b.tobytes(), preset=6)) + 4 * len(scales)
        lin_bits = packed * 8
        frac = np.bincount(c, minlength=4) / c.size
        ent = float(-(frac[frac > 0] * np.log2(frac[frac > 0])).sum())
        extra = {"quat_frac_levels": frac.round(4).tolist(), "entropy_bits_per_weight": ent}
    else:
        masks = [STEMask.apply(m.scores, m.k).to(torch.uint8).flatten().cpu().numpy() for m in lin_mods]
        mk = np.concatenate(masks)
        b = np.packbits(mk)
        packed = b.nbytes + 8  # + 64-bit seed
        comp = len(lzma.compress(b.tobytes(), preset=6)) + 8
        lin_bits = packed * 8
        extra = {"mask_keep_frac": float(mk.mean())}
    other_bytes = n_other * 2  # embeddings/pos/norm stored as BF16
    if args.emb_bits:  # Part 3d: token + position embeddings at emb_bits plus one FP16 scale per group; norm gains FP16
        n_emb = model.tok.weight.numel() + model.pos.weight.numel()
        other_bytes = n_emb * args.emb_bits / 8 + (n_emb // args.emb_group) * 2 + (n_other - n_emb) * 2
    whole_model_bytes = packed + other_bytes

# ---------------------------------------------------------------- samples
from tokenizers import Tokenizer  # noqa: E402
tk = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
prompts = ["Once upon a time, there was a little girl named Lily who",
           "Tom and his dog went to the park. Suddenly,",
           "The old man looked at the sky and said"]
samples = []
model.eval()
gs = torch.Generator(device=dev).manual_seed(7)
with torch.no_grad():
    for pr in prompts:
        idx = torch.tensor([tk.encode(pr).ids], device=dev)
        for _ in range(120):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(idx[:, -args.ctx:])[0, -1].float() / 0.8
            v, _ = lg.topk(40)
            lg[lg < v[-1]] = -float("inf")
            nxt = torch.multinomial(F.softmax(lg, -1), 1, generator=gs)
            if nxt.item() == meta["eot"]:
                break
            idx = torch.cat([idx, nxt[None]], 1)
        samples.append(tk.decode(idx[0].tolist()))

summary = dict(name=args.name, variant=args.variant, layers=args.layers, dim=args.dim, heads=args.dim // args.head_dim,
               ctx=args.ctx, batch=args.batch, lr=args.lr, emb_lr=emb_lr, tokens=tok_done, budget=total_steps * step_tokens,
               linear_weights=n_lin, other_params=n_other, final_val_loss=final, final_ppl=math.exp(final),
               tok_s=tps, train_time_s=train_time, wall_s=wall, nonfinite_losses=nonfinite,
               linear_bits_per_weight=lin_bits / n_lin, linear_packed_bytes=packed, linear_lzma_bytes=comp,
               other_bf16_bytes=n_other * 2, other_stored_bytes=other_bytes, emb_bits=args.emb_bits, emb_group=args.emb_group,
               whole_model_bytes=whole_model_bytes, seed=args.seed, samples=samples, **extra)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
torch.save(model.state_dict(), os.path.join(out, "ckpt.pt"))
status(name=args.name, tokens=tok_done, budget=total_steps * step_tokens, val_loss=final, tok_s=tps, state="done")
print(json.dumps({k: v for k, v in summary.items() if k != "samples"}), flush=True)
for s in samples:
    print("SAMPLE:", s.replace("\n", " "), flush=True)
