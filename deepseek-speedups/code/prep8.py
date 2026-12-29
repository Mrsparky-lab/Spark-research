"""Part 8a-prep: tokenise target-model answers + public pretraining text with the target tokenizer.

Outputs (in --out): {pub,dstrain,dsdev,dstest}.{tok(uint32),mask(uint8),oos(uint8)}.bin, docs_*.npy (start,len,resp_start,domain),
shortlist.npy (8192 most frequent target-answer tokens in dstrain), meta.json.
Doc format: BOS User prompt Assistant </think> answer EOS (chat mode, thinking off). mask=1 on answer tokens (+EOS).
oos[j]=1 if token j is neither in the shortlist nor earlier in the same document (needs a full-vocab head).
usage: python -I prep8.py --dl DIR --corpus corpus.jsonl --out DIR [--pub_tokens 120e6]
"""
import argparse, hashlib, json, os, random
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--dl", required=True)
p.add_argument("--corpus", required=True)
p.add_argument("--out", required=True)
p.add_argument("--pub_tokens", type=float, default=120e6)
p.add_argument("--shortlist", type=int, default=8192)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
T = Tokenizer.from_file(f"{a.dl}/tok/tokenizer.json")
V = T.get_vocab_size()
sid = lambda s: T.token_to_id(s)
BOS, EOS, USR, AST, ETH = sid("<｜begin▁of▁sentence｜>"), sid("<｜end▁of▁sentence｜>"), sid("<｜User｜>"), sid("<｜Assistant｜>"), sid("</think>")
assert None not in (BOS, EOS, USR, AST, ETH), (BOS, EOS, USR, AST, ETH)
enc = lambda xs: [e.ids for e in T.encode_batch(xs, add_special_tokens=False)]


def build(turns):
    """turns: list of (role, ids). returns tokens, mask"""
    toks, mask = [BOS], [0]
    for role, ids in turns:
        if role == "user":
            toks += [USR] + ids; mask += [0] * (1 + len(ids))
        else:
            toks += [AST, ETH] + ids + [EOS]; mask += [0, 0] + [1] * (len(ids) + 1)
    return toks, mask


# ---------------- target-model corpus
recs = [json.loads(l) for l in open(a.corpus)]
recs = [r for r in recs if r["response"].strip() and r.get("finish") in ("stop", "length")]
pi, ri = enc([r["prompt"] for r in recs]), enc([r["response"] for r in recs])
split = {}
for r in recs:
    h = int(hashlib.sha1(r["id"].encode()).hexdigest()[:8], 16) % 1000
    split[r["id"]] = "dstest" if h < 100 else ("dsdev" if h < 145 else "dstrain")
docs = {"dstrain": [], "dsdev": [], "dstest": []}
for r, pp, rr in zip(recs, pi, ri):
    t, m = build([("user", pp), ("asst", rr)])
    docs[split[r["id"]]].append((t, m, 0 if r["domain"] == "code" else 1))

# shortlist from dstrain answer tokens
cnt = Counter()
for t, m, _ in docs["dstrain"]:
    cnt.update(x for x, k in zip(t, m) if k)

# ---------------- public pretraining text (different prompts from the target corpus)
pub = []
mc = [json.loads(l) for l in open(f"{a.dl}/mc/data-oss_instruct-decontaminated.jsonl")]
random.Random(1).shuffle(mc)
uc = pq.read_table(f"{a.dl}/uc/data/train_sft-00000-of-00003-a3ecf92756993583.parquet", columns=["messages"]).to_pylist()
random.Random(2).shuffle(uc)
budget_code, budget_chat = a.pub_tokens * 0.45, a.pub_tokens * 0.55
n = 0
B = 4000
for i in range(0, len(mc), B):
    ch = mc[i:i + B]
    P, R = enc([x["problem"] for x in ch]), enc([x["solution"] for x in ch])
    for pp, rr in zip(P, R):
        t, m = build([("user", pp), ("asst", rr)]); pub.append((t, m, 0)); n += len(t)
    if n > budget_code:
        break
n_code = n
for i in range(0, len(uc), B):
    ch = uc[i:i + B]
    flat = [(j, mm["role"], mm["content"]) for j, x in enumerate(ch) for mm in x["messages"]]
    ids = enc([c for _, _, c in flat])
    conv = {}
    for (j, role, _), e in zip(flat, ids):
        conv.setdefault(j, []).append(("user" if role == "user" else "asst", e))
    for j in sorted(conv):
        t, m = build(conv[j])
        t, m = t[:4096], m[:4096]
        pub.append((t, m, 1)); n += len(t)
    if n - n_code > budget_chat:
        break
docs["pub"] = pub
pcnt = Counter()
for t, m, _ in pub[:20000]:
    pcnt.update(x for x, k in zip(t, m) if k)
score = {k: v + 1e-3 * pcnt.get(k, 0) for k, v in cnt.items()}
for k, v in pcnt.items():
    score.setdefault(k, 1e-3 * v)
sl = [k for k, _ in sorted(score.items(), key=lambda kv: -kv[1])]
sl = sorted(set(sl[: a.shortlist - 5]) | {BOS, EOS, USR, AST, ETH})
sl = np.array(sl[: a.shortlist], dtype=np.int64)
np.save(f"{a.out}/shortlist.npy", sl)
inS = np.zeros(V, dtype=bool); inS[sl] = True

meta = {"vocab": V, "special": {"bos": BOS, "eos": EOS, "user": USR, "assistant": AST, "end_think": ETH}, "shortlist": len(sl)}
for name, D in docs.items():
    tot = sum(len(t) for t, _, _ in D)
    tok = np.zeros(tot, np.uint32); msk = np.zeros(tot, np.uint8); oos = np.zeros(tot, np.uint8)
    idx = np.zeros((len(D), 4), np.int64); o = 0
    for i, (t, m, dom) in enumerate(D):
        tt = np.array(t, np.int64); L = len(t)
        seen = set(); f = np.zeros(L, np.uint8)
        for j, x in enumerate(t):
            if not inS[x] and x not in seen:
                f[j] = 1
            seen.add(x)
        tok[o:o + L] = tt; msk[o:o + L] = m; oos[o:o + L] = f
        rs = int(np.argmax(np.array(m) > 0)) if any(m) else L
        idx[i] = (o, L, rs, dom); o += L
    tok.tofile(f"{a.out}/{name}.tok.bin"); msk.tofile(f"{a.out}/{name}.mask.bin"); oos.tofile(f"{a.out}/{name}.oos.bin")
    np.save(f"{a.out}/docs_{name}.npy", idx)
    am = msk.astype(bool)
    meta[name] = {"docs": len(D), "tokens": int(tot), "answer_tokens": int(am.sum()),
                  "answer_tokens_code": int(sum(m.sum() if False else sum(mm) for t, mm, d in D if d == 0)),
                  "answer_in_shortlist": float(inS[tok[am]].mean()) if am.any() else None,
                  "answer_in_shortlist_or_ctx": float(1 - oos[am].mean()) if am.any() else None}
    print(name, meta[name], flush=True)
json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
