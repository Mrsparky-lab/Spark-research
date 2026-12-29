"""Part 4: teacher-forced pass of small + big model over mixed public text.
Records per token: small/big argmax, small entropy/maxprob/margin, small/big logprob of true token, big entropy.
"""
import sys, os, json, time, math
sys.path.insert(0, os.path.expanduser("~/p4-work/pylib"))
sys.path.insert(1, os.path.expanduser("~/p4-work/pylib-arrow"))
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM

W = os.path.expanduser("~/p4-work")
SMALL, BIG = W + "/models/Qwen2.5-0.5B-Instruct", W + "/models/Qwen2.5-14B-Instruct"
SEQ = 1024
PER_DOMAIN = int(os.environ.get("P4_PER_DOMAIN", 68000))
PROG = W + "/out/progress.txt"

tok = AutoTokenizer.from_pretrained(SMALL)
EOS = tok.eos_token or "<|endoftext|>"


def docs_code():
    t = pq.read_table(W + "/data/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet").to_pylist()
    for r in t:
        yield r["prompt"] + r["canonical_solution"]
    t = pq.read_table(W + "/data/mbpp/full/test-00000-of-00001.parquet").to_pylist()
    for r in t:
        yield '"""' + r["text"] + '"""\n' + r["code"] + "\n"


def docs_chat():
    import glob
    f = glob.glob(W + "/data/ultrachat_200k/data/test_sft-*.parquet")[0]
    t = pq.read_table(f, columns=["messages"]).to_pylist()
    for r in t[:3000]:
        yield tok.apply_chat_template(r["messages"], tokenize=False)


def docs_prose():
    t = pq.read_table(W + "/data/wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet").column("text").to_pylist()
    art = []
    for line in t:
        s = line.strip()
        if s.startswith("= ") and not s.startswith("= ="):
            if art:
                yield "\n".join(art)
            art = [s]
        elif s:
            art.append(s)
    if art:
        yield "\n".join(art)


def clean(s):
    return s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")


def windows(gen, domain):
    ids = []
    for d in gen:
        if domain == "prose":
            d = clean(d)
        ids += tok(d + ("" if domain == "chat" else EOS))["input_ids"]
        if len(ids) >= PER_DOMAIN + SEQ:
            break
    ids = ids[:(min(len(ids), PER_DOMAIN) // SEQ) * SEQ]
    return np.array(ids, dtype=np.int64).reshape(-1, SEQ)


@torch.no_grad()
def stats(model, x, full):
    logits = model(x).logits.float()[:, :-1]  # predict x[:,1:]
    lp = torch.log_softmax(logits, -1)
    tgt = x[:, 1:]
    out = {"lp_true": lp.gather(-1, tgt[..., None])[..., 0], "argmax": logits.argmax(-1)}
    p = lp.exp()
    out["entropy"] = -(p * lp).sum(-1)
    if full:
        top2 = p.topk(2, -1).values
        out["maxprob"] = top2[..., 0]
        out["margin"] = top2[..., 0] - top2[..., 1]
        out["top5"] = logits.topk(5, -1).indices
    return {k: v.cpu().numpy() for k, v in out.items()}


def main():
    dev = "cuda"
    data = {d: windows(g(), d) for d, g in [("code", docs_code), ("chat", docs_chat), ("prose", docs_prose)]}
    for d, a in data.items():
        print(d, a.shape, flush=True)
    t0 = time.time()
    small = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.bfloat16).to(dev).eval()
    big = AutoModelForCausalLM.from_pretrained(BIG, dtype=torch.bfloat16).to(dev).eval()
    print("loaded in", round(time.time() - t0, 1), "s", flush=True)
    total = sum(a.shape[0] for a in data.values())
    done = 0
    res = {}
    tb = ts = 0.0
    for d, arr in data.items():
        acc = []
        for i in range(0, arr.shape[0], 2):
            x = torch.from_numpy(arr[i:i + 2]).to(dev)
            torch.cuda.synchronize(); a = time.time()
            s = stats(small, x, True)
            torch.cuda.synchronize(); b = time.time()
            g = stats(big, x, False)
            torch.cuda.synchronize(); c = time.time()
            ts += b - a; tb += c - b
            acc.append((s, g))
            done += x.shape[0]
            open(PROG, "w").write(f"{done} {total}\n")
        cat = lambda part, k: np.concatenate([p[part][k] for p in acc], 0)
        res[d] = dict(
            s_arg=cat(0, "argmax"), b_arg=cat(1, "argmax"), s_ent=cat(0, "entropy"), s_max=cat(0, "maxprob"),
            s_mar=cat(0, "margin"), s_lp=cat(0, "lp_true"), b_lp=cat(1, "lp_true"), b_ent=cat(1, "entropy"),
            s_top5=cat(0, "top5"), tgt=arr[:, 1:])
        print(d, "done", flush=True)
    np.savez_compressed(W + "/out/tf.npz", **{f"{d}__{k}": v for d, r in res.items() for k, v in r.items()})
    ntok = total * (SEQ - 1)
    json.dump({"tokens": ntok, "small_s": ts, "big_s": tb, "small_tok_s": ntok / ts, "big_tok_s": ntok / tb,
               "per_domain_windows": {d: int(a.shape[0]) for d, a in data.items()}, "seq": SEQ},
              open(W + "/out/tf_meta.json", "w"), indent=1)
    print("all done", ntok, ts, tb, flush=True)


if __name__ == "__main__":
    main()
