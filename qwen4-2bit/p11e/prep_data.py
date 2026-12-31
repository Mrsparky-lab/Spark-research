#!/usr/bin/env python3
"""Part 11e: build the repair training set (token ids, packed into fixed-length rows).

Sources (all permissive, all *train* splits; nothing from HumanEval, WikiText-2 test or our held-out code set):
  code : CPython 3.12 standard library source (PSF), CodeAlpaca-20k (CC BY 4.0, as chat), MBPP train (CC BY 4.0, as chat)
  chat : UltraChat-200k train_sft shard 0 (MIT), rendered with the model's chat template, thinking off
  text : WikiText-103 train shard 0 (CC BY-SA 3.0)
Contamination filter: any document containing a stripped line (>= 40 chars) that also occurs in the HumanEval prompts or
canonical solutions, in the WikiText-2 test file or in the held-out code file is dropped.
Output: <out>/train.u32 (uint32 [rows, seq]), <out>/val.u32, <out>/meta.json
"""
import argparse, glob, json, os, random
import numpy as np, pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--tok", required=True)
ap.add_argument("--evaldata", required=True, help="dir with humaneval.jsonl, wt2-test.txt, code-test.txt")
ap.add_argument("--stdlib", default="/usr/lib/python3.12")
ap.add_argument("--out", required=True)
ap.add_argument("--seq", type=int, default=1024)
ap.add_argument("--target", type=int, default=24_000_000, help="total training tokens")
ap.add_argument("--mix", default="code:0.4,chat:0.35,text:0.25")
ap.add_argument("--val-rows", type=int, default=64)
a = ap.parse_args()
random.seed(1234)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.tok)
EOS = 248044  # <|endoftext|>, the model's document separator (also the PLE segment marker)

ban = set()
def add_ban(text):
    for ln in text.splitlines():
        s = ln.strip()
        if len(s) >= 40:
            ban.add(s)
for ln in open(f"{a.evaldata}/humaneval.jsonl"):
    r = json.loads(ln)
    add_ban(r.get("prompt", "")); add_ban(r.get("canonical_solution", "")); add_ban(r.get("test", ""))
add_ban(open(f"{a.evaldata}/wt2-test.txt", errors="replace").read())
add_ban(open(f"{a.evaldata}/code-test.txt", errors="replace").read())
dropped = {"code": 0, "chat": 0, "text": 0}
def clean(doc):
    return not any(ln.strip() in ban for ln in doc.splitlines() if len(ln.strip()) >= 40)

def chat(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)

def code_docs():
    files = sorted(glob.glob(f"{a.stdlib}/**/*.py", recursive=True))
    random.shuffle(files)
    ca = json.load(open(f"{a.raw}/codealpaca.json"))
    mb = pq.read_table(f"{a.raw}/mbpp-train.parquet").to_pylist()
    items = [("f", f) for f in files] + [("ca", r) for r in ca] + [("mb", r) for r in mb]
    random.shuffle(items)
    for kind, x in items:
        if kind == "f":
            try:
                t = open(x, errors="replace").read()
            except OSError:
                continue
            if len(t) < 200: continue
            yield t[:60000]
        elif kind == "ca":
            u = x["instruction"] + (("\n\n" + x["input"]) if x.get("input") else "")
            yield chat([{"role": "user", "content": u}, {"role": "assistant", "content": "```\n" + x["output"] + "\n```"}])
        else:
            u = x["text"] + "\nYour code should pass these tests:\n" + "\n".join(x["test_list"])
            yield chat([{"role": "user", "content": u}, {"role": "assistant", "content": "```python\n" + x["code"] + "\n```"}])

def chat_docs():
    for r in pq.read_table(f"{a.raw}/ultrachat-0.parquet", columns=["messages"]).to_pylist():
        yield chat([{"role": m["role"], "content": m["content"]} for m in r["messages"]])

def text_docs():
    col = pq.read_table(f"{a.raw}/wt103-train-0.parquet", columns=["text"]).column("text").to_pylist()
    buf = []
    for ln in col:
        if ln.startswith(" = ") and not ln.startswith(" = = ") and buf:
            yield "".join(buf); buf = []
        buf.append(ln)
    if buf: yield "".join(buf)

mix = {k: float(v) for k, v in (x.split(":") for x in a.mix.split(","))}
gens = {"code": code_docs(), "chat": chat_docs(), "text": text_docs()}
streams = {}
counts = {}
for k, g in gens.items():
    want = int(a.target * mix[k]) + a.val_rows * a.seq
    ids = []
    n = 0
    for d in g:
        if not clean(d):
            dropped[k] += 1; continue
        t = tok(d, add_special_tokens=False)["input_ids"] + [EOS]
        ids.append(np.asarray(t, dtype=np.uint32)); n += len(t)
        if n >= want: break
    streams[k] = np.concatenate(ids); counts[k] = int(n)
    print(k, n, "dropped", dropped[k], flush=True)

rows = {}
for k, s in streams.items():
    r = s[: len(s) // a.seq * a.seq].reshape(-1, a.seq)
    rows[k] = r
val = np.concatenate([rows[k][:a.val_rows // 3 + 1] for k in rows])
train = np.concatenate([rows[k][a.val_rows // 3 + 1:] for k in rows])
rng = np.random.default_rng(1234)
train = train[rng.permutation(len(train))]
os.makedirs(a.out, exist_ok=True)
train.tofile(f"{a.out}/train.u32"); val.tofile(f"{a.out}/val.u32")
json.dump({"seq": a.seq, "train_rows": int(len(train)), "val_rows": int(len(val)), "tokens_by_source": counts,
           "dropped_by_contamination_filter": dropped, "banned_lines": len(ban), "mix": mix}, open(f"{a.out}/meta.json", "w"), indent=1)
print(open(f"{a.out}/meta.json").read())
