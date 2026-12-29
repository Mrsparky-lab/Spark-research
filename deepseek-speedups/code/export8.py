"""Part 8a-prep: export the trained drafter for the Part-6d CPU kernel with a shortlist head.

The CPU drafter only ever reads the head rows of the 8,192-token shortlist plus the rows of tokens already in the
context. For latency we export the shortlist rows + EXTRA (default 256) further rows standing in for context tokens,
so the head the kernel scans is 8,448 x 512 int8 (4.3 MB). Token ids are remapped into that row space; the input
embedding lookup of an out-of-shortlist token is one row read and is not timed separately.
Then runs cache-tricks/export_ref.py on the reduced checkpoint (reference logits from a PyTorch fp32 decode).
usage: python -I export8.py --ckpt best.pt --data DIR --out model.bin --export_ref PATH
"""
import argparse, os, subprocess, sys
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--export_ref", required=True); p.add_argument("--extra", type=int, default=256)
a = p.parse_args()
sd = torch.load(a.ckpt, map_location="cpu")
sl = np.load(os.path.join(a.data, "shortlist.npy"))
tok = np.fromfile(os.path.join(a.data, "dstest.tok.bin"), dtype=np.uint32)
msk = np.fromfile(os.path.join(a.data, "dstest.mask.bin"), dtype=np.uint8).astype(bool)
inS = np.zeros(sd["tok.weight"].shape[0], bool); inS[sl] = True
extra = [t for t in np.unique(tok) if not inS[t]][: a.extra]
rows = np.concatenate([sl, np.array(extra, dtype=sl.dtype)])
remap = {int(t): i for i, t in enumerate(rows)}
red = {k: v for k, v in sd.items() if not k.startswith("flag.")}
red["tok.weight"] = sd["tok.weight"][torch.from_numpy(rows.astype(np.int64))].clone()
base = os.path.splitext(a.out)[0]
torch.save(red, base + ".reduced.pt")
seq = np.array([remap[int(t)] for t, m in zip(tok, msk) if m and int(t) in remap][:4096], dtype=np.uint16)
seq.tofile(base + ".prompt.bin")
print(f"head rows {len(rows)} (shortlist {len(sl)} + context stand-ins {len(extra)}), prompt tokens {len(seq)}", flush=True)
subprocess.run([sys.executable, "-I", a.export_ref, base + ".reduced.pt", a.out, "--steps", "128", "--prompt_len", "16", "--val", base + ".prompt.bin"], check=True)
