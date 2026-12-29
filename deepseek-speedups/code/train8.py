"""Part 8a-prep: cache-sized ternary drafter on the target model's tokenizer (129,280 tokens).

Model = Part 3 variant B recipe (BitNet b1.58-style ternary linear layers, 8-bit per-token activations,
STE; tied BF16 embedding/head, learned positions, RMSNorm) at d=512, 8 layers, 8 heads, ctx 1024, plus a tiny
"out-of-shortlist" flag head (d -> 1, BCE) that predicts when the next token is neither in the 8k shortlist nor
already in the context (i.e. when a drafter restricted to shortlist+context rows would need the full head).
Loss = CE over the full vocabulary on answer tokens only (mask) + 0.1 * flag BCE.
Training samples random packed windows from the token streams; --mix gives the sampling weight of each stream.
usage: python -I train8.py --data DIR --out DIR --name N --mix pub:1.0 [--init ckpt] --tokens 100e6 --lr 1.5e-3
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--name", required=True)
p.add_argument("--mix", required=True, help="stream:weight,... e.g. pub:0.2,dstrain:0.8")
p.add_argument("--init", default=None)
p.add_argument("--layers", type=int, default=8)
p.add_argument("--dim", type=int, default=512)
p.add_argument("--head_dim", type=int, default=64)
p.add_argument("--ctx", type=int, default=1024)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--tokens", type=float, default=100e6)
p.add_argument("--lr", type=float, default=1.5e-3)
p.add_argument("--emb_lr", type=float, default=None)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--warmup", type=float, default=0.02)
p.add_argument("--eval_every", type=float, default=10e6)
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--max_minutes", type=float, default=60)
p.add_argument("--flag_w", type=float, default=0.1)
args = p.parse_args()
torch.manual_seed(args.seed)
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
out = os.path.join(args.out, args.name)
os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(args.data, "meta.json")))
V = meta["vocab"]


def load(name):
    t = np.fromfile(os.path.join(args.data, f"{name}.tok.bin"), dtype=np.uint32)
    m = np.fromfile(os.path.join(args.data, f"{name}.mask.bin"), dtype=np.uint8)
    o = np.fromfile(os.path.join(args.data, f"{name}.oos.bin"), dtype=np.uint8)
    return t, m, o


streams = {}
for kv in args.mix.split(","):
    k, w = kv.split(":")
    streams[k] = (load(k), float(w))
dev_stream = load("dsdev")


class Lin(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(o, i)); nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        s = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        xq = (x * s).round().clamp(-128, 127) / s
        x = x + (xq - x).detach()
        w = self.weight
        sw = w.abs().mean().clamp(min=1e-5)
        wq = (w / sw).round().clamp(-1, 1) * sw
        return F.linear(x, w + (wq - w).detach())


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__(); self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.g, 1e-6)


class Block(nn.Module):
    def __init__(self, d, hd):
        super().__init__()
        self.h = d // hd
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.o, self.fc1, self.fc2 = Lin(d, 3 * d), Lin(d, d), Lin(d, 4 * d), Lin(4 * d, d)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, C))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class Drafter(nn.Module):
    def __init__(self):
        super().__init__()
        d = args.dim
        self.tok = nn.Embedding(V, d); self.pos = nn.Embedding(args.ctx, d)
        nn.init.normal_(self.tok.weight, std=0.02); nn.init.normal_(self.pos.weight, std=0.01)
        self.blocks = nn.ModuleList([Block(d, args.head_dim) for _ in range(args.layers)])
        self.nf = RMSNorm(d)
        self.flag = nn.Linear(d, 1)

    def hidden(self, idx):
        x = self.tok(idx) + self.pos.weight[: idx.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.nf(x)

    def forward(self, idx, tgt, msk, oos):
        h = self.hidden(idx)
        sel = msk.reshape(-1).nonzero().squeeze(1)
        hs = h.reshape(-1, h.shape[-1])[sel]
        logits = F.linear(hs, self.tok.weight)
        ce = F.cross_entropy(logits.float(), tgt.reshape(-1)[sel])
        fl = F.binary_cross_entropy_with_logits(self.flag(hs).squeeze(1).float(), oos.reshape(-1)[sel].float())
        acc = (logits.argmax(-1) == tgt.reshape(-1)[sel]).float().mean()
        return ce, fl, acc


model = Drafter().to(dev)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location=dev))
lin = [p_ for n, p_ in model.named_parameters() if n.endswith(".weight") and any(s in n for s in ("qkv", ".o.", "fc1", "fc2"))]
ids = {id(x) for x in lin}
oth = [p_ for p_ in model.parameters() if id(p_) not in ids]
n_lin = sum(x.numel() for x in lin); n_oth = sum(x.numel() for x in oth)
print(f"[{args.name}] ternary linear {n_lin/1e6:.2f}M, other (emb/pos/norm/flag) {n_oth/1e6:.2f}M", flush=True)
opt = torch.optim.AdamW([{"params": lin, "lr": args.lr, "weight_decay": args.wd, "base": args.lr},
                         {"params": oth, "lr": args.emb_lr or args.lr, "weight_decay": 0.0, "base": args.emb_lr or args.lr}],
                        betas=(0.9, 0.95), fused=True)
step_tok = args.batch * args.ctx
total = int(args.tokens // step_tok)
warm = max(1, int(args.warmup * total))
lr_mult = lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
fwd = torch.compile(model)
rng = np.random.default_rng(args.seed)
names = list(streams); w = np.array([streams[k][1] for k in names]); w = w / w.sum()


def window(st, off):
    t, m, o = st
    sl = slice(off, off + args.ctx + 1)
    return t[sl].astype(np.int64), m[sl], o[sl]


def batch(gen=rng, fixed=None):
    X = np.zeros((args.batch, args.ctx + 1), np.int64); M = np.zeros_like(X, dtype=np.uint8); O = np.zeros_like(M)
    for b in range(args.batch):
        if fixed is not None:
            st, off = dev_stream, fixed[b]
        else:
            st = streams[names[gen.choice(len(names), p=w)]][0]
            off = gen.integers(0, len(st[0]) - args.ctx - 1)
        X[b], M[b], O[b] = window(st, off)
    X = torch.from_numpy(X).to(dev); M = torch.from_numpy(M).to(dev); O = torch.from_numpy(O).to(dev)
    return X[:, :-1], X[:, 1:], M[:, 1:].bool(), O[:, 1:]


dl = len(dev_stream[0])
dev_offs = [np.random.RandomState(b).randint(0, dl - args.ctx - 1, args.batch) for b in range(16)]


@torch.no_grad()
def evaluate():
    model.eval(); c = f = a = 0.0
    for offs in dev_offs:
        x, y, m, o = batch(fixed=offs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ce, fl, acc = fwd(x, y, m, o)
        c += ce.item(); f += fl.item(); a += acc.item()
    model.train(); n = len(dev_offs)
    return c / n, f / n, a / n


log = open(os.path.join(out, "log.jsonl"), "w")
t0 = time.time(); best = None; nxt = 0
for s in range(total):
    for g in opt.param_groups:
        g["lr"] = g["base"] * lr_mult(s)
    if s * step_tok >= nxt or s == total - 1:
        ce, fl, acc = evaluate()
        rec = {"step": s, "tokens": s * step_tok, "dev_ce": ce, "dev_flag_bce": fl, "dev_top1": acc, "min": (time.time() - t0) / 60}
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        json.dump({**rec, "total_tokens": total * step_tok, "state": "running"}, open(os.path.join(out, "status.json"), "w"))
        if best is None or ce < best:
            best = ce; torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        nxt += args.eval_every
        if (time.time() - t0) / 60 > args.max_minutes:
            print("time limit", flush=True); break
    x, y, m, o = batch()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ce, fl, acc = fwd(x, y, m, o)
    (ce + args.flag_w * fl).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
torch.save(model.state_dict(), os.path.join(out, "last.pt"))
ce, fl, acc = evaluate()
rec = {"final": True, "tokens": total * step_tok, "dev_ce": ce, "dev_flag_bce": fl, "dev_top1": acc, "best_dev_ce": best, "min": (time.time() - t0) / 60,
       "ternary_linear_params": n_lin, "other_params": n_oth}
print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n")
json.dump({**rec, "state": "done"}, open(os.path.join(out, "status.json"), "w"))
