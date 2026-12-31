#!/usr/bin/env python3
"""Part 11e: check the PyTorch model against llama.cpp (WikiText-2 test ppl, same chunking as llama-perplexity -c 2048)
and time forward / forward+backward. Saves top-32 log-probs of the scored tokens for a student-vs-teacher KL check."""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
import p11e_model as PM

ap = argparse.ArgumentParser()
ap.add_argument("--experts", default="student")
ap.add_argument("--chunks", type=int, default=8)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--out", required=True)
ap.add_argument("--attn", default="sdpa")
ap.add_argument("--bwd", action="store_true")
a = ap.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(f"{PM.HF}/tokenizer-compat")
ids = tok(open(os.path.expanduser("~/p11/data/wt2-test.txt")).read(), add_special_tokens=False)["input_ids"]
t0 = time.time()
model = PM.load_model(a.experts, attn=a.attn)
print(f"loaded in {time.time() - t0:.0f}s, cuda mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
nll = 0.0; cnt = 0; tops = []; res = {"chunks": []}
for c in range(a.chunks):
    x = torch.tensor(ids[c * a.ctx:(c + 1) * a.ctx], device="cuda")[None]
    torch.cuda.synchronize(); t1 = time.time()
    with torch.no_grad():
        h = PM.hidden(model, x)[0, a.ctx // 2 - 1:-1]
        lp = F.log_softmax(model.lm_head(h).float(), -1)
    torch.cuda.synchronize(); dt = time.time() - t1
    tgt = x[0, a.ctx // 2:]
    nll += float(-lp.gather(1, tgt[:, None]).sum()); cnt += tgt.numel()
    v, i = lp.topk(32, -1)
    tops.append((i.cpu().numpy().astype(np.int32), v.cpu().numpy().astype(np.float32)))
    res["chunks"].append({"chunk": c + 1, "running_ppl": math.exp(nll / cnt), "fwd_s": dt, "tok_per_s": a.ctx / dt})
    print(json.dumps(res["chunks"][-1]), flush=True)
if a.bwd:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    for bs in (1, 4, 8):
        x = torch.tensor(ids[:bs * 1024], device="cuda").reshape(bs, 1024)
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t1 = time.time()
        h = PM.hidden(model, x)
        loss = (h.float() ** 2).mean()
        loss.backward()
        torch.cuda.synchronize(); dt = time.time() - t1
        g = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
        model.zero_grad(set_to_none=True)
        r = {"bwd_rows": bs, "fwd_bwd_s": dt, "tok_per_s": bs * 1024 / dt, "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "gradsum": g}
        res.setdefault("bwd", []).append(r); print(json.dumps(r), flush=True)
os.makedirs(a.out, exist_ok=True)
np.save(f"{a.out}/top_idx.npy", np.stack([t[0] for t in tops])); np.save(f"{a.out}/top_lp.npy", np.stack([t[1] for t in tops]))
json.dump(res, open(f"{a.out}/validate.json", "w"), indent=1)
