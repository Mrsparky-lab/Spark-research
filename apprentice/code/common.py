"""Part 7/7b shared helpers: data, prompts, batched greedy generation with confidence stats,
teacher-forced scoring, speculative-decoding simulation, sandboxed unit tests."""
import sys, os, json, re, glob, subprocess, tempfile, resource, math
sys.path.insert(0, os.path.expanduser("~/p7b-work/pylib"))  # transformers 4.57.6, hub 0.36, tokenizers 0.22, accelerate
import numpy as np, torch, pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor

W = os.path.expanduser(os.environ.get("P7_WORK", "~/p7b-work"))
W4 = W
SMALL, BIG = W4 + "/models/Qwen2.5-0.5B-Instruct", W4 + "/models/Qwen2.5-14B-Instruct"
DEV = "cuda"
TEMPS = [0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]  # 7b: temperature-scaled confidence / NLL grid

ANS_INSTR = "Write the Python function. Reply with only the code in one ```python block, no explanation."
RAT_INSTR = ("First explain briefly, step by step, how you would solve it (a few sentences). "
             "Then give the code in one ```python block.")


def mbpp_user(r, instr):
    return r["text"] + "\nYour code should pass these tests:\n" + "\n".join(r["test_list"]) + "\n\n" + instr


def he_user(r):
    return ("Complete this Python function. Reply with the complete function (including imports and the signature) "
            "in one ```python block, no explanation.\n```python\n" + r["prompt"] + "```")


def chat_ids(tok, user, maxlen=None):
    s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    ids = tok(s)["input_ids"]
    return ids


def extract_code(t):
    blocks = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", t, re.S)
    if blocks:
        return max(blocks, key=len)
    m = re.search(r"```(?:python|py)?\s*\n(.*)", t, re.S)  # unterminated block
    if m:
        return m.group(1)
    return t


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_NPROC, (512, 512))


def run_prog(prog, timeout=10):
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py")
        open(f, "w").write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", f], cwd=d, capture_output=True, timeout=timeout,
                               preexec_fn=_limits, stdin=subprocess.DEVNULL)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def mbpp_prog(r, text):
    return (r.get("test_setup_code") or "") + "\n" + extract_code(text) + "\n\n" + "\n".join(r["test_list"]) + "\n"


def he_prog(r, text):
    c = extract_code(text)
    body = (r["prompt"] + "\n" + c) if ("def " + r["entry_point"]) in c else (r["prompt"] + c)
    return body + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n"


def run_tests(progs, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(run_prog, progs))


def code_stop(text):
    return text.count("```") >= 2


@torch.no_grad()
def generate(model, tok, prompts, max_new, stop_fn=None, bs=64, stats=False, prog=None, tok_budget=12000):
    """Greedy batched generation (left padding, own loop; finished rows are dropped from the batch/KV cache).
    Returns list of dict(text, ids, maxp, ent, hit_eos)."""
    from transformers import DynamicCache
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>")}
    eos_t = torch.tensor(sorted(eos), device=DEV)
    pad = tok.convert_tokens_to_ids("<|endoftext|>")
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    res = [None] * len(prompts)
    b0 = 0
    while b0 < len(order):
        # prompts sorted longest first: cap prefill tokens per batch (memory: GB10 GPU memory is system RAM)
        nb = max(4, min(bs, tok_budget // max(1, len(prompts[order[b0]]))))
        idx = order[b0:b0 + nb]
        P = [prompts[i] for i in idx]
        L = max(len(p) for p in P)
        x = torch.full((len(P), L), pad, dtype=torch.long)
        am = torch.zeros((len(P), L), dtype=torch.long)
        for j, p in enumerate(P):
            x[j, L - len(p):] = torch.tensor(p); am[j, L - len(p):] = 1
        x, am = x.to(DEV), am.to(DEV)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        cache = DynamicCache()
        out = model(input_ids=x, attention_mask=am, position_ids=pos, past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
        gen = [[] for _ in P]; mp = [[] for _ in P]; en = [[] for _ in P]; fin = [False] * len(P)
        mT = [[] for _ in P]
        act = list(range(len(P)))  # batch row -> original row j
        last = pos[:, -1]
        for step in range(max_new):
            lg = out.logits[:, -1].float()
            nxt = lg.argmax(-1)
            if stats:
                lp = torch.log_softmax(lg, -1)
                mpx = lp.max(-1).values.exp().tolist(); ent = (-(lp.exp() * lp).sum(-1)).tolist()
                mpT = torch.stack([torch.log_softmax(lg / t, -1).max(-1).values.exp() for t in TEMPS], 1).tolist()
            nl = nxt.tolist()
            for r, j in enumerate(act):
                gen[j].append(nl[r])
                if stats:
                    mp[j].append(mpx[r]); en[j].append(ent[r]); mT[j].append(mpT[r])
                if nl[r] in eos:
                    fin[j] = True
            if stop_fn is not None and step % 8 == 7:
                for j in act:
                    if not fin[j] and stop_fn(tok.decode(gen[j])):
                        fin[j] = True
            keep = [r for r, j in enumerate(act) if not fin[j]]
            if not keep:
                break
            if len(keep) < len(act):
                kt = torch.tensor(keep, device=DEV)
                cache.batch_select_indices(kt)
                am, last, nxt = am[kt], last[kt], nxt[kt]
                act = [act[r] for r in keep]
            am = torch.cat([am, torch.ones((len(act), 1), dtype=am.dtype, device=DEV)], 1)
            last = last + 1
            out = model(input_ids=nxt[:, None], attention_mask=am, position_ids=last[:, None], past_key_values=cache,
                        use_cache=True)
        for j, i in enumerate(idx):
            g = gen[j]
            if g and g[-1] in eos:
                g = g[:-1]
            res[i] = {"ids": g, "text": tok.decode(g), "maxp": mp[j][:len(g)], "ent": en[j][:len(g)],
                      "hit_eos": len(g) < len(gen[j]),
                      # 7b: per-temperature confidence = mean over the answer of (1 - max-prob at temperature T)
                      "conf_T": ([float(np.mean([1 - x[k] for x in mT[j][:len(g)]])) for k in range(len(TEMPS))]
                                 if (stats and len(g)) else [1.0] * len(TEMPS))}
        del cache, out
        torch.cuda.empty_cache()
        b0 += nb
        if prog:
            prog(min(b0, len(order)), len(order))
    return res


@torch.no_grad()
def tf_score(model, prompts, targets, bs=8, pad=151643):
    """Teacher-forced: for each (prompt, target ids) return per-target-token match (argmax==target), entropy,
    maxprob and NLL of the target token."""
    res = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -(len(prompts[i]) + len(targets[i])))
    for b0 in range(0, len(order), bs):
        idx = order[b0:b0 + bs]
        seqs = [prompts[i] + targets[i] for i in idx]
        L = max(len(s) for s in seqs)
        x = torch.full((len(seqs), L), pad, dtype=torch.long); am = torch.zeros_like(x)
        for j, s in enumerate(seqs):
            x[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
        x, am = x.to(DEV), am.to(DEV)
        lg = model(input_ids=x, attention_mask=am).logits
        for j, i in enumerate(idx):
            p, t = len(prompts[i]), len(targets[i])
            if t == 0:
                res[i] = {"match": [], "ent": [], "maxp": [], "nll": [], "nll_T": [0.0] * len(TEMPS)}; continue
            l = lg[j, p - 1:p - 1 + t].float()
            lp = torch.log_softmax(l, -1)
            tt = torch.tensor(targets[i], device=DEV)
            res[i] = {"match": (l.argmax(-1) == tt).tolist(), "ent": (-(lp.exp() * lp).sum(-1)).tolist(),
                      "maxp": lp.max(-1).values.exp().tolist(), "nll": (-lp.gather(-1, tt[:, None])[:, 0]).tolist(),
                      # 7b: summed target NLL at each temperature (for fitting a temperature on master answers)
                      "nll_T": [float(-torch.log_softmax(l / t, -1).gather(-1, tt[:, None]).sum()) for t in TEMPS]}
        del lg
    return res


def spec_sim(match, ent, k=None, th=None, maxdraft=32):
    """Greedy speculative decoding along the teacher's own greedy path (output == teacher output).
    Returns (tokens, big_passes). k: fixed draft length. th: gated drafting (draft until entropy > th or maxdraft)."""
    n = len(match); i = 0; passes = 0
    while i < n:
        passes += 1
        j = i
        while True:
            if not match[j]:
                i = j + 1; break  # rejected at j: big's correction token
            stop = (k is not None and j - i + 1 >= k) or (th is not None and (ent[j] > th or j - i + 1 >= maxdraft))
            if stop or j == n - 1:
                i = j + 2; break  # all drafts accepted + bonus token
            j += 1
    return n, passes
