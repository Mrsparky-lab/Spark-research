"""Part 5a: small TinyStories transformer with product-key memory layers.

Same model/data/optimiser/schedule/eval as Part 3's train.py (variant A, dense
BF16 autocast), except that in the layers listed in --mem_layers the FFN
(fc1/gelu/fc2) is replaced by a product-key memory layer (Lample et al. 2019,
"Large Memory Layers with Product Keys"; also the layer used in "Memory Layers
at Scale", 2024):

  q      = W_q x                          (d -> H * dk), split into 2 halves
  s1, s2 = q_half1 . K1, q_half2 . K2     (each against n_sub sub-keys)
  top-k of each half, then top-k of the k*k sums -> k slot ids per head
  out    = sum_h sum_i softmax(score)_i * V[slot_i]    (V: n_sub^2 x d table)

The value table V is the "knowledge table" (large, read sparsely); W_q and the
sub-keys K1/K2 are the "index" (small). --mem_layers "" gives the plain dense
baseline (identical to Part 3 variant A).

Usage: python -I train_mem.py --name M --mem_layers 2,5 --n_sub 1024 ...
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--layers", type=int, default=8)
p.add_argument("--dim", type=int, default=448)
p.add_argument("--head_dim", type=int, default=64)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--tokens", type=float, default=129990656)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--mem_lr", type=float, default=None, help="peak LR for value table (default = lr)")
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--warmup", type=float, default=0.02)
p.add_argument("--mem_layers", default="2,5")
p.add_argument("--n_sub", type=int, default=1024)
p.add_argument("--mem_heads", type=int, default=4)
p.add_argument("--mem_k", type=int, default=32)
p.add_argument("--mem_dk", type=int, default=256)
p.add_argument("--eval_every", type=float, default=4e6)
p.add_argument("--eval_batches", type=int, default=24)
p.add_argument("--data", default=os.path.expanduser("~/small-models-data/tok"))
p.add_argument("--out", default=os.path.expanduser("~/p5a/runs"))
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--compile", type=int, default=1)
p.add_argument("--max_minutes", type=float, default=60)
p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after N steps")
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
mem_layers = [int(s) for s in args.mem_layers.split(",") if s.strip()]


class Lin(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(o, i))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        return F.linear(x, self.weight)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.g, 1e-6)


class PKM(nn.Module):
    def __init__(self, d, n_sub, H, dk, k):
        super().__init__()
        self.n_sub, self.H, self.dk, self.k = n_sub, H, dk, k
        self.qproj = Lin(d, H * dk)
        self.keys = nn.Parameter(torch.randn(H, 2, n_sub, dk // 2) / math.sqrt(dk // 2))
        self.values = nn.Parameter(torch.randn(n_sub * n_sub, d) * d ** -0.5)

    def lookup(self, x):
        """Index part: returns (slot ids [N,H,k] int64, weights [N,H,k] fp32)."""
        N = x.shape[0]
        H, k, ns, h2 = self.H, self.k, self.n_sub, self.dk // 2
        q = self.qproj(x).view(N, H, 2, h2)
        q = F.rms_norm(q.float(), (h2,), None, 1e-6)
        s = torch.einsum("nhpd,hpkd->nhpk", q, self.keys.float())  # N,H,2,n_sub
        s1, i1 = s[:, :, 0].topk(k, dim=-1)
        s2, i2 = s[:, :, 1].topk(k, dim=-1)
        allsc = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).view(N, H, k * k)
        sc, ij = allsc.topk(k, dim=-1)
        idx = i1.gather(-1, ij // k) * ns + i2.gather(-1, ij % k)
        w = F.softmax(sc, dim=-1)
        return idx, w

    def forward(self, x):
        B, T, C = x.shape
        idx, w = self.lookup(x.reshape(B * T, C))
        o = F.embedding_bag(idx.view(-1, self.k), self.values, per_sample_weights=w.view(-1, self.k).to(self.values.dtype), mode="sum")
        return o.view(B * T, self.H, C).sum(1).view(B, T, C).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, hd, mem):
        super().__init__()
        self.h = d // hd
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = Lin(d, 3 * d)
        self.o = Lin(d, d)
        self.mem = mem
        if mem:
            self.pkm = PKM(d, args.n_sub, args.mem_heads, args.mem_dk, args.mem_k)
        else:
            self.fc1 = Lin(d, 4 * d)
            self.fc2 = Lin(4 * d, d)

    def attn(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.o(a.transpose(1, 2).reshape(B, T, C))

    def forward(self, x):
        x = self.attn(x)
        if self.mem:
            return x + self.pkm(self.n2(x))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        d = args.dim
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(args.ctx, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)
        self.blocks = nn.ModuleList([Block(d, args.head_dim, i in mem_layers) for i in range(args.layers)])
        self.nf = RMSNorm(d)

    def forward(self, idx, tgt=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = F.linear(self.nf(x), self.tok.weight)
        if tgt is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, V), tgt.reshape(-1))


model = GPT().to(dev)
named = dict(model.named_parameters())
val_p = [p for n, p in named.items() if n.endswith(".values")]
lin_p = [p for n, p in named.items() if n.endswith(".weight") and any(s in n for s in ("qkv", ".o.", "fc1", "fc2", "qproj"))]
key_p = [p for n, p in named.items() if n.endswith(".keys")]
ids = {id(p) for p in val_p + lin_p + key_p}
other_p = [p for p in model.parameters() if id(p) not in ids]
n_val = sum(p.numel() for p in val_p)
n_lin = sum(p.numel() for p in lin_p)
n_key = sum(p.numel() for p in key_p)
n_other = sum(p.numel() for p in other_p)
print(f"[{args.name}] linear {n_lin/1e6:.2f}M, sub-keys {n_key/1e6:.2f}M, value table {n_val/1e6:.1f}M, other {n_other/1e6:.2f}M", flush=True)

# FLOPs per token (forward multiply-adds, excluding attention scores and head)
d = args.dim
ffn_macs = 2 * d * 4 * d
H, kk, ns, dk = args.mem_heads, args.mem_k, args.n_sub, args.mem_dk
pkm_macs = d * H * dk + H * 2 * ns * (dk // 2) + H * kk * d
print(f"[{args.name}] per-token MACs: FFN {ffn_macs/1e6:.2f}M vs PKM {pkm_macs/1e6:.2f}M", flush=True)

mem_lr = args.mem_lr or args.lr
groups = [{"params": lin_p, "lr": args.lr, "weight_decay": args.wd, "base": args.lr},
          {"params": other_p + key_p, "lr": args.lr, "weight_decay": 0.0, "base": args.lr}]
if val_p:
    groups.append({"params": val_p, "lr": mem_lr, "weight_decay": 0.0, "base": mem_lr})
opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)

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


@torch.no_grad()
def slot_usage():
    """Fraction of table rows hit, and share of hits taken by the top 1% rows, on 6 val batches."""
    res = {}
    for i, b in enumerate(model.blocks):
        if not b.mem:
            continue
        cnt = torch.zeros(args.n_sub ** 2, device=dev)
        for offs in val_offs[:6]:
            x, _ = batch(val_data, offs=offs)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.tok(x) + model.pos(torch.arange(x.shape[1], device=dev))
                for bb in model.blocks[:i]:
                    h = bb(h)
                h = b.attn(h)
                idx, _ = b.pkm.lookup(b.n2(h).reshape(-1, d))
            cnt += torch.bincount(idx.flatten(), minlength=cnt.numel()).float()
        srt = cnt.sort(descending=True).values
        tot = srt.sum()
        res[f"layer{i}"] = dict(rows_hit_frac=float((cnt > 0).float().mean()),
                                top1pct_share=float(srt[: max(1, cnt.numel() // 100)].sum() / tot),
                                top10pct_share=float(srt[: max(1, cnt.numel() // 10)].sum() / tot),
                                lookups=int(tot))
    return res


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
    if args.max_steps and step >= args.max_steps:
        break
    if tok_done >= next_eval and not args.max_steps:
        vl = evaluate()
        last_val = vl
        rec = dict(tokens=tok_done, wall=time.time() - t_start, train_time=train_time, val_loss=vl, ppl=math.exp(vl))
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"[{args.name}] tok {tok_done/1e6:.1f}M val {vl:.4f} wall {rec['wall']:.0f}s", flush=True)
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
        if args.max_steps:
            print(f"[{args.name}] step {step} loss {lv:.3f} tok/s {tps:.0f} mem {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)

if args.max_steps:
    print(f"[{args.name}] SMOKE tok/s {tok_done/max(train_time,1e-9):.0f} peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
    raise SystemExit(0)

final = evaluate()
wall = time.time() - t_start
tps = tok_done / max(train_time, 1e-9)
log.write(json.dumps(dict(tokens=tok_done, wall=wall, train_time=train_time, val_loss=final, ppl=math.exp(final))) + "\n"); log.flush()
print(f"[{args.name}] FINAL val {final:.4f} ppl {math.exp(final):.2f} tok/s {tps:.0f} wall {wall:.0f}s", flush=True)
usage = slot_usage() if mem_layers else {}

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

summary = dict(name=args.name, mem_layers=mem_layers, n_sub=args.n_sub, slots=args.n_sub ** 2 if mem_layers else 0,
               mem_heads=H, mem_k=kk, mem_dk=dk, layers=args.layers, dim=d, ctx=args.ctx, batch=args.batch,
               lr=args.lr, mem_lr=mem_lr, seed=args.seed, tokens=tok_done, budget=total_steps * step_tokens,
               linear_params=n_lin, subkey_params=n_key, value_params=n_val, other_params=n_other,
               ffn_macs_per_token=ffn_macs, pkm_macs_per_token=pkm_macs,
               final_val_loss=final, final_ppl=math.exp(final), tok_s=tps, train_time_s=train_time, wall_s=wall,
               peak_gpu_gib=torch.cuda.max_memory_allocated() / 2 ** 30, nonfinite_losses=nonfinite,
               slot_usage=usage, samples=samples)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
sd = {k: (v.to(torch.bfloat16) if k.endswith(".values") else v) for k, v in model.state_dict().items()}
torch.save(sd, os.path.join(out, "ckpt.pt"))
status(name=args.name, tokens=tok_done, budget=total_steps * step_tokens, val_loss=final, tok_s=tps, state="done")
print(json.dumps({k: v for k, v in summary.items() if k != "samples"}), flush=True)
for s in samples:
    print("SAMPLE:", s.replace("\n", " "), flush=True)
