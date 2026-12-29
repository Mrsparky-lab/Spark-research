"""Part 10: train one MrSparky v0 variant (or a baseline) on TinyStories.

Data, tokeniser, context, batch, optimiser, schedule and validation slice are the
same as Part 3 (small-models/train.py). With --quant dense --pattern AAAAAAAA
--pos learned --mem_layers "" this is Part 3's run A.

Usage: python -I train_v0.py --name V0 --quant ternary --pattern MMMAMMMA --pos none --mem_layers 5 --lr 2e-3
"""
import argparse
import json
import lzma
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v0 import LM, Lin, PKM  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--quant", choices=["dense", "ternary"], default="ternary")
p.add_argument("--pattern", default="MMMAMMMA")
p.add_argument("--pos", choices=["learned", "none"], default="none")
p.add_argument("--mem_layers", default="5")
p.add_argument("--dim", type=int, default=448)
p.add_argument("--head_dim", type=int, default=64)
p.add_argument("--expand", type=int, default=1)
p.add_argument("--d_state", type=int, default=64)
p.add_argument("--chunk", type=int, default=64)
p.add_argument("--n_sub", type=int, default=256)
p.add_argument("--mem_heads", type=int, default=4)
p.add_argument("--mem_k", type=int, default=32)
p.add_argument("--mem_dk", type=int, default=256)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--tokens", type=float, default=129990656)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--warmup", type=float, default=0.02)
p.add_argument("--eval_every", type=float, default=4e6)
p.add_argument("--eval_batches", type=int, default=24)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=1234)
p.add_argument("--compile", type=int, default=1)
p.add_argument("--max_minutes", type=float, default=60)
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

cfg = dict(quant=args.quant, pattern=args.pattern, pos=args.pos, dim=args.dim, head_dim=args.head_dim, expand=args.expand,
           d_state=args.d_state, chunk=args.chunk, n_sub=args.n_sub, mem_heads=args.mem_heads, mem_k=args.mem_k,
           mem_dk=args.mem_dk, ctx=args.ctx, mem_layers=[int(s) for s in args.mem_layers.split(",") if s.strip()])
model = LM(cfg, V).to(dev)
lin_mods = [m for m in model.modules() if isinstance(m, Lin)]
lin_params = [m.weight for m in lin_mods]
lin_ids = {id(p) for p in lin_params}
table_params = [m.values for m in model.modules() if isinstance(m, PKM)]
other_params = [p for p in model.parameters() if id(p) not in lin_ids]
n_lin = sum(p.numel() for p in lin_params)
n_table = sum(p.numel() for p in table_params)
n_other = sum(p.numel() for p in other_params) - n_table
print(f"[{args.name}] linear {n_lin/1e6:.2f}M, memory table {n_table/1e6:.2f}M, other {n_other/1e6:.2f}M", flush=True)

opt = torch.optim.AdamW([
    {"params": lin_params, "lr": args.lr, "weight_decay": args.wd, "base": args.lr},
    {"params": other_params, "lr": args.lr, "weight_decay": 0.0, "base": args.lr},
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


torch.cuda.reset_peak_memory_stats()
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

final = evaluate()
wall = time.time() - t_start
tps = tok_done / max(train_time, 1e-9)
log.write(json.dumps(dict(tokens=tok_done, wall=wall, train_time=train_time, val_loss=final, ppl=math.exp(final))) + "\n"); log.flush()
print(f"[{args.name}] FINAL val {final:.4f} tok/s {tps:.0f}", flush=True)

# ---------------------------------------------------------------- storage (as it would be stored)
with torch.no_grad():
    if args.quant == "ternary":
        nb = 0
        for m in lin_mods:
            nb += math.ceil(m.weight.numel() / 5) + 4  # 5 trits per byte + FP32 scale
        lin_bytes = nb
    else:
        lin_bytes = n_lin * 2
    table_bytes = n_table * 2  # BF16 value rows
    other_bytes = n_other * 2  # embeddings, norms, conv, A/dt/D, sub-keys in BF16
summary = dict(name=args.name, cfg=cfg, lr=args.lr, seed=args.seed, tokens=tok_done, final_val_loss=final, final_ppl=math.exp(final),
               tok_s=tps, train_time_s=train_time, wall_s=wall, nonfinite_losses=nonfinite,
               peak_train_mem_gib=torch.cuda.max_memory_allocated() / 2**30,
               linear_weights=n_lin, table_params=n_table, other_params=n_other,
               linear_bytes=lin_bytes, table_bytes=table_bytes, other_bytes=other_bytes,
               whole_model_bytes=lin_bytes + table_bytes + other_bytes)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
torch.save({"cfg": cfg, "state": model.state_dict()}, os.path.join(out, "ckpt.pt"))
status(name=args.name, tokens=tok_done, budget=total_steps * step_tokens, val_loss=final, tok_s=tps, state="done")
print(json.dumps(summary), flush=True)
