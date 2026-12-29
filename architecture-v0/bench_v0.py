"""Part 10 benchmarks for trained checkpoints.

  check   : full-sequence logits vs prefill + step-by-step decoding (must agree)
  speed   : batch-1 (and batch-16) prefill time, decode tok/s and GPU memory at contexts 256 / 4K / 32K
            with synthetic random-token inputs. For a model with learned positions the position
            table is extended with random rows: timing only, its outputs are meaningless.
  passkey : zero-shot long-range recall. A sentence 'The secret password is "w1 w2 w3".' is
            inserted between TinyStories validation stories at a random depth (10-90%); the
            prompt ends with 'The secret password is "' and the model decodes greedily.
            Score = exact match of all three words, and fraction of words right.
            A control with the key sentence removed gives the chance rate.

Usage: python -I bench_v0.py --ckpt <run>/ckpt.pt --data <tok_dir> --out <json> [--max_passkey 16384]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v0 import LM, cache_bytes  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--contexts", default="256,4096,32768")
p.add_argument("--passkey_lens", default="256,1024,2048,4096,8192,16384")
p.add_argument("--trials", type=int, default=40)
p.add_argument("--gen", type=int, default=128)
args = p.parse_args()
dev = "cuda"
meta = json.load(open(os.path.join(args.data, "meta.json")))
ck = torch.load(args.ckpt, map_location="cpu")
cfg = ck["cfg"]
model = LM(cfg, meta["vocab"]).to(dev)
model.load_state_dict(ck["state"])
model.eval()
model.freeze()
learned = cfg["pos"] == "learned"
res = {"cfg": cfg}
ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731


def extend_pos(n):
    if learned and model.pos.weight.shape[0] < n:
        old = model.pos.weight.data
        new = torch.randn(n, old.shape[1], device=dev) * old.std()
        new[: old.shape[0]] = old
        model.pos = nn.Embedding.from_pretrained(new, freeze=True)


# ------------------------------------------------------------- 1. consistency check
torch.manual_seed(0)
idx = torch.randint(0, meta["vocab"], (2, 200), device=dev)
with torch.no_grad(), ac():
    full = model(idx).float()
    lg, caches, n = model.prefill(idx[:, :150], 200)
    errs = [(lg[:, 0].float() - full[:, 149]).abs().max().item()]
    for t in range(150, 199):
        lg = model.step(idx[:, t:t + 1], caches, t)
        errs.append((lg[:, 0].float() - full[:, t]).abs().max().item())
res["check_max_abs_logit_diff"] = max(errs)
res["check_logit_scale"] = full.abs().max().item()
print("check max |diff|", max(errs), "logit max", res["check_logit_scale"], flush=True)


# ------------------------------------------------------------- 2. speed / memory vs context
def bench(bs, L):
    extend_pos(L + args.gen + 1)
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    x = torch.randint(0, meta["vocab"], (bs, L), device=dev)
    with torch.no_grad(), ac():
        torch.cuda.synchronize(); t0 = time.time()
        lg, caches, n = model.prefill(x, L + args.gen + 1)
        torch.cuda.synchronize(); tp = time.time() - t0
        tok = lg[:, -1].argmax(-1, keepdim=True)
        for i in range(8):  # warm-up steps (not timed)
            lg = model.step(tok, caches, n + i); tok = lg[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize(); t0 = time.time()
        steps = args.gen - 8
        for i in range(steps):
            lg = model.step(tok, caches, n + 8 + i); tok = lg[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize(); td = time.time() - t0
    r = dict(batch=bs, context=L, prefill_s=tp, prefill_tok_s=bs * L / tp, decode_tok_s=bs * steps / td,
             ms_per_step=1000 * td / steps, cache_mib=cache_bytes(caches) / 2**20,
             peak_extra_gib=(torch.cuda.max_memory_allocated() - base) / 2**30)
    del caches
    print(json.dumps(r), flush=True)
    return r


ctxs = [int(c) for c in args.contexts.split(",")]
res["speed"] = []
for bs in (1, 16):
    for L in ctxs:
        try:
            res["speed"].append(bench(bs, L))
        except torch.OutOfMemoryError:
            res["speed"].append(dict(batch=bs, context=L, oom=True))
            torch.cuda.empty_cache()

# ------------------------------------------------------------- 3. passkey
from tokenizers import Tokenizer  # noqa: E402
tk = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
eot = meta["eot"]
bounds = np.flatnonzero(np.asarray(val[:3_000_000]) == eot)
WORDS = ["apple", "tiger", "river", "candle", "rocket", "garden", "pencil", "dragon", "button", "castle",
         "turtle", "cookie", "monkey", "basket", "window", "planet", "rabbit", "bridge", "teapot", "jacket",
         "pirate", "flower", "spider", "carrot", "lemon", "robot", "piano", "zebra", "pillow", "kitten"]
rng = np.random.RandomState(42)
q_ids = tk.encode(' The secret password is "').ids
res["passkey"] = []
for L in [int(x) for x in args.passkey_lens.split(",")]:
    if learned and L > cfg["ctx"]:
        res["passkey"].append(dict(length=L, skipped="learned positions end at the training context"))
        continue
    hit = words = ctrl_words = 0
    for t in range(args.trials):
        w = rng.choice(WORDS, 3, replace=False)
        key = tk.encode(f' The secret password is "{w[0]} {w[1]} {w[2]}".').ids
        need = L - len(key) - len(q_ids)
        s = bounds[rng.randint(0, len(bounds) - 400)] + 1
        filler = np.asarray(val[s:s + need]).astype(np.int64)
        depth = rng.uniform(0.1, 0.9)
        cut = int(depth * need)
        nb = np.flatnonzero(filler[:cut] == eot)  # insert right after a story boundary if there is one nearby
        if len(nb) and cut - nb[-1] < 300:
            cut = nb[-1] + 1
        for ctrl in (False, True):
            seq = np.concatenate([filler[:cut], [] if ctrl else key, filler[cut:], q_ids]).astype(np.int64)
            x = torch.from_numpy(seq)[None].to(dev)
            with torch.no_grad(), ac():
                lg, caches, n = model.prefill(x, len(seq) + 12)
                outt = []
                tok = lg[:, -1].argmax(-1, keepdim=True)
                for i in range(10):
                    outt.append(tok.item())
                    lg = model.step(tok, caches, n + i); tok = lg[:, -1].argmax(-1, keepdim=True)
            got = tk.decode(outt).replace('"', " ").replace(".", " ").split()[:3]
            nw = sum(a == b for a, b in zip(got, w))
            if ctrl:
                ctrl_words += nw
            else:
                words += nw
                hit += int(nw == 3)
            del caches
    r = dict(length=L, trials=args.trials, exact=hit / args.trials, word_acc=words / (3 * args.trials),
             control_word_acc=ctrl_words / (3 * args.trials))
    print(json.dumps(r), flush=True)
    res["passkey"].append(r)
json.dump(res, open(args.out, "w"), indent=1)
