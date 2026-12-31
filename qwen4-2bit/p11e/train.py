#!/usr/bin/env python3
"""Part 11e: end-to-end scale repair ("QAD-lite", EfficientQAT E2E-QP style) of our 2-bit Qwen4.

Frozen: every 2-bit code, and every non-expert weight. Trained: one log-multiplier s per Q2_0 block (block = 64 inputs),
d = d0 * exp(s), for all routed-expert tensors of layers 0-39 (~503M scalars).
Loss: KL(teacher || student) on each position, using the teacher's top-32 log-probs plus one bucket for the rest of
the vocabulary: sum_i p_i (log p_i - log q_i) + p_rest (log p_rest - log q_rest).
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import p11e_model as PM

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rows", type=int, default=0)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=30)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--save-every", type=int, default=200)
ap.add_argument("--val-rows", type=int, default=32)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--status", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
meta = json.load(open(f"{a.data}/meta.json")); S = meta["seq"]; K = 32


def load_split(split, n):
    X = np.fromfile(f"{a.data}/{split}.u32", dtype=np.uint32).reshape(-1, S)
    done = int(open(f"{a.data}/{split}.tk_done").read())
    n = done if n == 0 else min(n, done)
    I = np.memmap(f"{a.data}/{split}.tk_idx.i32", dtype=np.int32, mode="r").reshape(-1, S, K)
    L = np.memmap(f"{a.data}/{split}.tk_lp.f16", dtype=np.float16, mode="r").reshape(-1, S, K)
    return X[:n], I, L, n


Xtr, Itr, Ltr, Ntr = load_split("train", a.rows)
Xva, Iva, Lva, Nva = load_split("val", a.val_rows)
steps = Ntr // a.bs if a.max_steps == 0 else min(a.max_steps, Ntr // a.bs)
print(f"train rows {Ntr} ({Ntr * S / 1e6:.1f}M tok), steps {steps}, val rows {Nva}", flush=True)

model = PM.load_model("student")
params = [p for n, p in model.named_parameters() if p.requires_grad]
print(f"trainable scalars: {sum(p.numel() for p in params) / 1e6:.1f}M in {len(params)} tensors", flush=True)
start_step = 0
ck = f"{a.out}/ckpt.pt"
opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
if os.path.exists(ck):
    st = torch.load(ck, map_location="cuda")
    for p, s in zip(params, st["s"]):
        p.data.copy_(s)
    opt.load_state_dict(st["opt"]); start_step = st["step"]
    print(f"resumed at step {start_step}", flush=True)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
for _ in range(start_step):
    sched.step()
lm_w = model.lm_head.weight


def kl_chunk(h, tidx, tlp):
    logits = F.linear(h, lm_w).float()
    lse = torch.logsumexp(logits, -1, keepdim=True)
    lq = logits.gather(-1, tidx) - lse
    p = tlp.exp()
    pr = (1 - p.sum(-1)).clamp_min(1e-6)
    qr = (1 - lq.exp().sum(-1)).clamp_min(1e-6)
    kl = (p * (tlp - lq)).sum(-1) + pr * (pr.log() - qr.log())
    top1 = (logits.argmax(-1) == tidx[..., 0]).float()
    return kl.sum(), top1.sum()


def batch_loss(x, tidx, tlp, grad):
    h = PM.hidden(model, x)[:, :-1]  # positions 0..S-2 predict tokens 1..S-1
    tidx = tidx[:, :-1]; tlp = tlp[:, :-1]
    tot = 0.0; t1 = 0.0
    n = h.shape[0] * h.shape[1]
    hs = h.reshape(-1, h.shape[-1]); ti = tidx.reshape(-1, K); tl = tlp.reshape(-1, K)
    for c in range(0, n, 1024):
        if grad:
            k, m = checkpoint(kl_chunk, hs[c:c + 1024], ti[c:c + 1024], tl[c:c + 1024], use_reentrant=False)
        else:
            k, m = kl_chunk(hs[c:c + 1024], ti[c:c + 1024], tl[c:c + 1024])
        tot = tot + k; t1 = t1 + float(m)
    return tot / n, t1 / n


def to_dev(X, I, L, r0, r1):
    return (torch.from_numpy(X[r0:r1].astype(np.int64)).cuda(), torch.from_numpy(np.asarray(I[r0:r1]).astype(np.int64)).cuda(),
            torch.from_numpy(np.asarray(L[r0:r1]).astype(np.float32)).cuda())


def evaluate():
    model.eval()
    ks = []; ts = []
    with torch.no_grad():
        for r0 in range(0, Nva, a.bs):
            x, i, l = to_dev(Xva, Iva, Lva, r0, min(r0 + a.bs, Nva))
            k, t = batch_loss(x, i, l, grad=False)
            ks.append(float(k)); ts.append(t)
    model.train()
    return float(np.mean(ks)), float(np.mean(ts))


hist = json.load(open(f"{a.out}/hist.json")) if os.path.exists(f"{a.out}/hist.json") and start_step else {"train": [], "val": []}
if start_step == 0:
    v0 = evaluate(); hist["val"].append({"step": 0, "kl": v0[0], "top1": v0[1]})
    print(json.dumps(hist["val"][-1]), flush=True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
t0 = time.time(); ema = None
for step in range(start_step, steps):
    x, i, l = to_dev(Xtr, Itr, Ltr, step * a.bs, (step + 1) * a.bs)
    loss, top1 = batch_loss(x, i, l, grad=True)
    loss.backward()
    gn = float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params)))
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    lv = float(loss); ema = lv if ema is None else 0.98 * ema + 0.02 * lv
    smax = max(float(p.detach().abs().max()) for p in params)
    hist["train"].append({"step": step + 1, "kl": lv, "top1": top1, "gnorm": gn, "lr": sched.get_last_lr()[0], "s_absmax": smax})
    el = time.time() - t0
    rate = (step + 1 - start_step) / el
    if (step + 1) % 10 == 0:
        print(json.dumps({**hist["train"][-1], "ema": ema, "sec_per_step": 1 / rate}), flush=True)
    if (step + 1) % a.eval_every == 0 or step + 1 == steps:
        v = evaluate(); hist["val"].append({"step": step + 1, "kl": v[0], "top1": v[1]})
        print(json.dumps(hist["val"][-1]), flush=True)
    if (step + 1) % a.save_every == 0 or step + 1 == steps:
        torch.save({"s": [p.detach() for p in params], "opt": opt.state_dict(), "step": step + 1}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        json.dump(hist, open(f"{a.out}/hist.json", "w"))
    if a.status:
        json.dump({"step": step + 1, "steps": steps, "ema": ema, "first_val": hist["val"][0], "last_val": hist["val"][-1],
                   "sec_per_step": 1 / rate, "eta_min": (steps - step - 1) / rate / 60}, open(a.status, "w"))
# final scales (fp16, exactly what goes into the GGUF)
sc = {}
for L, layer in enumerate(model.model.layers):
    for nm in ("gate", "up", "down"):
        sc[f"{L}.{nm}"] = layer.mlp.experts.scales_fp16(nm).detach().cpu()
torch.save(sc, f"{a.out}/scales_fp16.pt")
json.dump(hist, open(f"{a.out}/hist.json", "w"))
print("done", flush=True)
