"""Part 4 optional free-running check on HumanEval (first N problems), greedy.
Modes:
  small    : 0.5B only
  big      : 14B only
  gate@th  : small decodes; when small entropy > th the big model is recalled (catches up on the context
             in one pass) and its argmax replaces the small token. Not exact.
  spec@th  : gated speculative: small drafts until entropy > th (or 32 drafts); then the big model verifies
             the whole pending stretch in ONE pass and corrects the first mismatch. Output == big greedy
             (up to bf16 numerics); cost = number of big passes.
Counts big forward passes (= full weight reads if big weights were streamed from SSD).
"""
import sys, os, json, time, math, subprocess, tempfile
sys.path.insert(0, os.path.expanduser("~/p4-work/pylib"))
sys.path.insert(1, os.path.expanduser("~/p4-work/pylib-arrow"))
import numpy as np, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

W = os.path.expanduser("~/p4-work")
SMALL, BIG = W + "/models/Qwen2.5-0.5B-Instruct", W + "/models/Qwen2.5-14B-Instruct"
N = int(sys.argv[1]); THS = [float(x) for x in sys.argv[2].split(",")]
MAXNEW, MAXDRAFT = 300, 32
STOPS = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
tok = AutoTokenizer.from_pretrained(SMALL)
dev = "cuda"
small = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.bfloat16).to(dev).eval()
big = AutoModelForCausalLM.from_pretrained(BIG, dtype=torch.bfloat16).to(dev).eval()
EOS = set([tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")])
probs = pq.read_table(W + "/data/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet").to_pylist()[:N]


class M:
    def __init__(self, model):
        self.m, self.cache, self.n, self.calls = model, DynamicCache(), 0, 0

    @torch.no_grad()
    def feed(self, toks):  # feed toks[self.n:], return logits for those positions
        x = torch.tensor([toks[self.n:]], device=dev)
        out = self.m(x, past_key_values=self.cache, use_cache=True)
        self.n = len(toks); self.calls += 1
        return out.logits[0].float()

    def crop(self, k):
        if k < self.n:
            self.cache.crop(k); self.n = k


def ent(l):
    lp = torch.log_softmax(l, -1)
    return float(-(lp.exp() * lp).sum())


def done_text(ids, plen):
    t = tok.decode(ids[plen:])
    cut = min([t.find(s) for s in STOPS if s in t] + [len(t)])
    return t[:cut], cut < len(t)


def run(prompt, mode, th):
    ids = tok(prompt)["input_ids"]; plen = len(ids)
    S, B = M(small), M(big)
    recalls = 0
    if mode in ("small", "big", "gate"):
        while True:
            if mode == "big":
                t = int(B.feed(ids)[-1].argmax())
            else:
                l = S.feed(ids)[-1]; t = int(l.argmax())
                if mode == "gate" and ent(l) > th:
                    t = int(B.feed(ids)[-1].argmax()); recalls += 1
            ids.append(t)
            txt, stop = done_text(ids, plen)
            if t in EOS or stop or len(ids) - plen >= MAXNEW:
                return txt, len(ids) - plen, B.calls, recalls
    # gated speculative
    verified = plen  # tokens[:verified] are big-greedy-exact
    B.feed(ids[:plen - 1])
    while True:
        need = False
        l = S.feed(ids)[-1]; t = int(l.argmax()); e = ent(l)
        ids.append(t)
        ndraft = len(ids) - verified
        if e > th or ndraft >= MAXDRAFT or t in EOS or len(ids) - plen >= MAXNEW or done_text(ids, plen)[1]:
            need = True
        if not need:
            continue
        # verify: big cache holds ids[:verified-1]
        L = B.feed(ids)  # logits for positions verified-1 .. len-1
        pred = L.argmax(-1).tolist()  # pred[i] predicts ids[verified+i]
        draft = ids[verified:]
        j = 0
        while j < len(draft) and draft[j] == pred[j]:
            j += 1
        if j == len(draft):
            newtok = pred[j]  # bonus token
            ids = ids + [newtok]
        else:
            ids = ids[:verified + j] + [pred[j]]
        verified = len(ids)
        B.crop(verified - 1); S.crop(min(S.n, verified - 1))
        txt, stop = done_text(ids, plen)
        if ids[-1] in EOS or (j < len(draft) and draft[j] in EOS and False) or stop or len(ids) - plen >= MAXNEW \
                or any(x in EOS for x in ids[plen:]):
            return txt, len(ids) - plen, B.calls, recalls


def check(p, completion):
    prog = p["prompt"] + completion + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py"); open(f, "w").write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", f], cwd=d, capture_output=True, timeout=10)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


modes = [("small", 0), ("big", 0)] + [("gate", t) for t in THS] + [("spec", t) for t in THS]
res = {}
big_out = {}
for mi, (mode, th) in enumerate(modes):
    key = mode if mode in ("small", "big") else f"{mode}@{th}"
    rows = []; t0 = time.time()
    for i, p in enumerate(probs):
        txt, ntok, calls, rec = run(p["prompt"], mode, th)
        ok = check(p, txt)
        if mode == "big":
            big_out[i] = txt
        rows.append({"task": p["task_id"], "pass": ok, "new_tokens": ntok, "big_calls": calls, "recalls": rec,
                     "same_as_big": (txt == big_out.get(i)) if mode != "big" else True})
        open(W + "/out/progress_fr.txt", "w").write(f"{mi} {len(modes)} {i+1} {len(probs)} {key}\n")
    tot = sum(r["new_tokens"] for r in rows)
    res[key] = {"pass_rate": float(np.mean([r["pass"] for r in rows])), "new_tokens": tot,
                "big_calls_per_token": sum(r["big_calls"] for r in rows) / tot,
                "same_output_as_big": float(np.mean([r["same_as_big"] for r in rows])),
                "wall_s": time.time() - t0, "rows": rows}
    print(key, {k: v for k, v in res[key].items() if k != "rows"}, flush=True)
    json.dump(res, open(W + "/out/freerun.json", "w"), indent=1)
print("all done")
