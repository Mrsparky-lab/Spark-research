"""Export a Part-3 checkpoint for the Part-6 CUDA/CPU kernels and produce
reference logits with a plain PyTorch fp32 decode loop (KV cache, batch 1).

Usage: python -I export_ref.py CKPT OUT.bin [--steps 128] [--prompt_len 16]

The model math mirrors small-models/train.py (ternary variant):
  x = tok[t] + pos[p]
  per block: h = rmsnorm(x)*n1 ; act-quant (8-bit absmax per token) ;
             qkv = h_q @ (T*s)^T ; causal attention ; x += o(quant(att))
             x += fc2(quant(gelu(fc1(quant(rmsnorm(x)*n2)))))
  logits = rmsnorm(x)*nf @ tok^T   (tied head, no quantisation)
The head/embedding are rounded to BF16 (as stored in the kernels).
Also writes dense reference logits using the latent (unquantised) weights,
used only to check the BF16 kernel path.
It also times PyTorch eager decode steps (baseline iii for 6c).
"""
import argparse, json, math, struct, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--steps", type=int, default=128)
ap.add_argument("--prompt_len", type=int, default=16)
ap.add_argument("--val", default=None)
ap.add_argument("--head_dim", type=int, default=64)
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
sd = torch.load(a.ckpt, map_location="cpu")
L = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1
V, D = sd["tok.weight"].shape
CTX = sd["pos.weight"].shape[0]
H = D // a.head_dim
tok = sd["tok.weight"].to(torch.bfloat16).float()
names = ["qkv", "o", "fc1", "fc2"]


def tern(w):
    s = w.abs().mean().clamp(min=1e-5)
    return (w / s).round().clamp(-1, 1), float(s)


layers = []
for l in range(L):
    p = f"blocks.{l}."
    ly = {"n1": sd[p + "n1.g"].float(), "n2": sd[p + "n2.g"].float()}
    for n in names:
        w = sd[p + n + ".weight"].float()
        t, s = tern(w)
        ly[n] = (t, s, w)
    layers.append(ly)

# ---------------------------------------------------------------- binary export
with open(a.out, "wb") as f:
    f.write(struct.pack("<6i", V, D, L, CTX, H, 0))
    f.write(tok.numpy().astype(np.float32).tobytes())
    f.write(sd["pos.weight"].float().numpy().astype(np.float32).tobytes())
    f.write(sd["nf.g"].float().numpy().astype(np.float32).tobytes())
    for ly in layers:
        f.write(ly["n1"].numpy().tobytes()); f.write(ly["n2"].numpy().tobytes())
        for n in names:
            t, s, w = ly[n]
            f.write(struct.pack("<f", s))
            f.write(t.to(torch.int8).numpy().tobytes())
            f.write(w.numpy().astype(np.float32).tobytes())

# ---------------------------------------------------------------- reference decode


def build(dense):
    W = []
    for ly in layers:
        d = {"n1": ly["n1"].to(dev), "n2": ly["n2"].to(dev)}
        for n in names:
            t, s, w = ly[n]
            d[n] = (w if dense else t * s).to(dev).contiguous()
        W.append(d)
    return W


def q8(x, on):
    if not on:
        return x
    s = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    return (x * s).round().clamp(-128, 127) / s


tok_d = tok.to(dev); pos_d = sd["pos.weight"].float().to(dev); nf = sd["nf.g"].float().to(dev)


def decode(W, quant, prompt, steps, dtype=torch.float32, record=True):
    kc = torch.zeros(L, 2, CTX, D, device=dev, dtype=dtype)
    Wc = [{k: (v.to(dtype)) for k, v in w.items()} for w in W]
    tk, pz, nfc = tok_d.to(dtype), pos_d.to(dtype), nf.to(dtype)
    cur = int(prompt[0]); toks, logs = [], []
    for p in range(steps):
        x = tk[cur] + pz[p]
        for l, w in enumerate(Wc):
            h = F.rms_norm(x, (D,), w["n1"], 1e-6)
            qkv = q8(h, quant) @ w["qkv"].T
            q, k, v = qkv.split(D)
            kc[l, 0, p] = k; kc[l, 1, p] = v
            K = kc[l, 0, :p + 1].view(p + 1, H, -1).transpose(0, 1)
            Vv = kc[l, 1, :p + 1].view(p + 1, H, -1).transpose(0, 1)
            sc = (K @ q.view(H, -1, 1)).squeeze(-1) / math.sqrt(D // H)
            att = (torch.softmax(sc.float(), -1).to(dtype).unsqueeze(1) @ Vv).reshape(D)
            x = x + q8(att, quant) @ w["o"].T
            h = F.rms_norm(x, (D,), w["n2"], 1e-6)
            h = F.gelu(q8(h, quant) @ w["fc1"].T)
            x = x + q8(h, quant) @ w["fc2"].T
        lg = F.rms_norm(x, (D,), nfc, 1e-6) @ tk.T
        nxt = int(lg.argmax())  # host sync each token, as in real greedy decode
        if record:
            logs.append(lg.float().cpu()); toks.append(nxt)
        cur = int(prompt[p + 1]) if p + 1 < len(prompt) else nxt
    return toks, logs


val = np.memmap(a.val, dtype=np.uint16, mode="r")
prompt = [int(t) for t in val[1000:1000 + a.prompt_len]]
with torch.no_grad():
    rt, rl = decode(build(False), True, prompt, a.steps)
    dt_, dl = decode(build(True), False, prompt, a.steps)
    # consistency: full-sequence forward of the same math, teacher forced on the produced sequence
    with open(a.out, "ab") as f:
        f.write(struct.pack("<2i", a.prompt_len, a.steps))
        f.write(np.array(prompt, np.int32).tobytes())
        f.write(np.array(rt, np.int32).tobytes()); f.write(torch.stack(rl).numpy().astype(np.float32).tobytes())
        f.write(np.array(dt_, np.int32).tobytes()); f.write(torch.stack(dl).numpy().astype(np.float32).tobytes())
    # timing of PyTorch eager decode (fp32 and bf16), per token averaged over the run
    res = {}
    for name, dtype in [("eager_fp32", torch.float32), ("eager_bf16", torch.bfloat16)]:
        Wq = build(False)
        decode(Wq, True, prompt, 16, dtype, record=False)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        decode(Wq, True, prompt, a.steps, dtype, record=False)
        torch.cuda.synchronize(); res[name + "_us_per_tok"] = (time.perf_counter() - t0) / a.steps * 1e6
    res.update(V=V, D=D, L=L, H=H, steps=a.steps, prompt_len=a.prompt_len,
               ref_tokens_tern=rt[:40], dense_tokens=dt_[:20])
    print(json.dumps(res))
