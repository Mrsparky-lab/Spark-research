"""Tokenise the local engine's greedy answers (W3) and the vanilla answers for the same prompt ids into eval8's format."""
import json, sys, os
import numpy as np
from tokenizers import Tokenizer
data, w3, corpus, out = sys.argv[1:5]
T = Tokenizer.from_file(os.path.join(data, "tokenizer.json"))
meta = json.load(open(os.path.join(data, "meta.json")))["special"]
BOS, EOS, USR, AST, ETH = meta["bos"], meta["eos"], meta["user"], meta["assistant"], meta["end_think"]
loc = {}
for l in open(w3):
    r = json.loads(l)
    if "text" in r and r["text"].strip() and r.get("finish") in ("stop", "length"):
        loc[r["id"]] = r
van = {json.loads(l)["id"]: json.loads(l) for l in open(corpus)}
os.makedirs(out, exist_ok=True)
for name, src in (("dslocal", {k: loc[k]["text"] for k in loc}), ("dsvan", {k: van[k]["response"] for k in loc})):
    toks = []; idx = []; o = 0
    for k in sorted(src):
        p = T.encode(van[k]["prompt"], add_special_tokens=False).ids
        a = T.encode(src[k], add_special_tokens=False).ids
        t = [BOS, USR] + p + [AST, ETH] + a + [EOS]
        rs = len(p) + 4
        idx.append((o, len(t), rs, 0 if van[k]["domain"] == "code" else 1)); toks += t; o += len(t)
    np.array(toks, np.uint32).tofile(os.path.join(out, name + ".tok.bin"))
    np.save(os.path.join(out, "docs_%s.npy" % name), np.array(idx, np.int64))
    print(name, len(idx), o)
