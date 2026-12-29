"""Part 6b: how often does a large-vocab model's argmax / true next token fall
inside a small output-head shortlist, and can a shortlist + fallback be exact?

Model: an open 151,936-token-vocab model (Qwen2.5-1.5B, tied head 151936 x 1536).
Text (public): Wikipedia (wikitext-2), instruction/chat (databricks-dolly-15k),
code (CPython standard-library sources). Token frequencies come from a disjoint
calibration split of the same three sources.

Shortlists:  F_N = N most frequent calibration tokens;  F_N+ctx = F_N plus every
token already seen in the (up to 1024-token) context.
Policies:
  * heuristic: accept the shortlist argmax if its shortlist-softmax prob > tau,
    else compute the full head; report fallback rate and silent-error rate.
  * certified-exact: vocab rows are k-means clustered offline; per cluster store
    centroid c and radius r. For any row j in the cluster, h.w_j <= h.c + |h| r.
    Evaluate the shortlist, then the centroid bounds, then exactly evaluate only
    clusters whose bound beats the current best. The result equals the full-head
    argmax by construction; we report how many rows had to be read.
Usage: python -I vocab_shortlist.py OUT.json   (paths via env, see below)
"""
import glob, json, math, os, sys, time
sys.path.insert(0, os.path.expanduser("~/p6/pylib"))
import torch
import torch.nn.functional as F

HF = os.path.expanduser("~/p6/hf/hub")
MODEL = glob.glob(f"{HF}/models--Qwen--Qwen2.5-1.5B/snapshots/*")[0]
WIKI = glob.glob(f"{HF}/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1")[0]
DOLLY = glob.glob(f"{HF}/datasets--databricks--databricks-dolly-15k/snapshots/*/*.jsonl")[0]
PYLIB = "/usr/lib/python3.12"
out_path = sys.argv[1]
TOK_PER_DOMAIN = int(os.environ.get("P6_TOK", 49152))
CHUNK = 1024
dev = "cuda"
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402  (wikitext is parquet)

tk = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, use_kernels=False).to(dev).eval()
W = model.get_output_embeddings().weight.float()  # [V, d]
V, Dm = W.shape


def wiki(split):
    f = glob.glob(f"{WIKI}/{split}-*.parquet")[0]
    return "".join(pq.read_table(f).column("text").to_pylist())


dl = [json.loads(l) for l in open(DOLLY)]
def dolly(rows):
    return "\n\n".join(f"User: {r['instruction']}\n{r['context']}\nAssistant: {r['response']}".replace("\n\n\n", "\n") for r in rows)


pyf = sorted(glob.glob(f"{PYLIB}/*.py"))
def code(files):
    return "\n\n".join(open(f, errors="ignore").read() for f in files)


calib = {"wiki": wiki("train"), "chat": dolly(dl[: len(dl) - 3000]), "code": code(pyf[::2])}
test = {"wiki": wiki("test"), "chat": dolly(dl[len(dl) - 3000:]), "code": code(pyf[1::2])}

# ---- token frequencies on calibration text
cnt = torch.zeros(V, dtype=torch.long)
for k, t in calib.items():
    ids = torch.tensor(tk(t[:20_000_000])["input_ids"])
    cnt += torch.bincount(ids, minlength=V)[:V]
order = torch.argsort(cnt, descending=True)
NS = [2048, 4096, 8192, 16384, 32768]

# ---- offline clustering of head rows for certified bounds
def kmeans(X, k, iters=8, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g, device=X.device)[:k]].clone()
    for _ in range(iters):
        a = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
        for i in range(0, X.shape[0], 16384):
            a[i:i + 16384] = torch.cdist(X[i:i + 16384], C).argmin(1)
        s = torch.zeros_like(C).index_add_(0, a, X); n = torch.bincount(a, minlength=k).clamp(min=1)
        C = s / n[:, None]
    for i in range(0, X.shape[0], 16384):
        a[i:i + 16384] = torch.cdist(X[i:i + 16384], C).argmin(1)
    r = torch.zeros(k, device=X.device).scatter_reduce_(0, a, (X - C[a]).norm(dim=1), "amax")
    return C, r, a

clusters = {}
for k in [1024, 4096]:
    t0 = time.time(); C, r, a = kmeans(W, k); clusters[k] = (C, r, a)
    print(f"kmeans k={k} {time.time()-t0:.1f}s median radius {r.median():.3f} median |w| {W.norm(dim=1).median():.3f}", flush=True)

res = {"model": "Qwen2.5-1.5B", "V": V, "d": Dm, "tokens_per_domain": TOK_PER_DOMAIN, "domains": {}}
TAUS = [0.3, 0.5, 0.7, 0.9]
for dom, text in test.items():
    ids = torch.tensor(tk(text[:3_000_000])["input_ids"][: TOK_PER_DOMAIN + 1])
    st = {f"N{n}": {"argmax_in": 0, "true_in": 0, "ctx_argmax_in": 0, "ctx_true_in": 0, "ctx_size": 0,
                    **{f"tau{t}_fallback": 0 for t in TAUS}, **{f"tau{t}_error": 0 for t in TAUS},
                    **{f"ctx_tau{t}_fallback": 0 for t in TAUS}, **{f"ctx_tau{t}_error": 0 for t in TAUS},
                    **{f"cert{k}_rows": 0 for k in clusters}} for n in NS}
    npos = 0; top1_true = 0
    for c0 in range(0, len(ids) - 1, CHUNK):
        x = ids[c0:c0 + CHUNK + 1]
        if len(x) < 2:
            break
        inp, tgt = x[:-1].to(dev), x[1:].to(dev)
        with torch.no_grad():
            h = model.model(inp[None]).last_hidden_state[0].float()  # final-normed hidden [T, d]
            lg = h @ W.T                                             # [T, V] exact fp32 head
            am = lg.argmax(1)
            top1_true += (am == tgt).sum().item()
            T = inp.shape[0]; npos += T
            # context sets: token seen at any earlier position (incl. current input)
            ar = torch.arange(T, device=dev)
            firstpos = torch.full((V,), 1 << 30, dtype=torch.long, device=dev).scatter_reduce_(0, inp, ar, "amin")
            seen = firstpos[None] <= ar[:, None]                     # [T, V]
            hn = h.norm(dim=1)
            for n in NS:
                inF = torch.zeros(V, dtype=torch.bool, device=dev); inF[order[:n].to(dev)] = True
                for tagp, S in [("", inF[None].expand(T, V)), ("ctx_", inF[None] | seen)]:
                    s = st[f"N{n}"]
                    a_in = S.gather(1, am[:, None])[:, 0]; t_in = S.gather(1, tgt[:, None])[:, 0]
                    s[tagp + "argmax_in"] += a_in.sum().item(); s[tagp + "true_in"] += t_in.sum().item()
                    if tagp:
                        s["ctx_size"] += S.sum().item()
                    ls = lg.masked_fill(~S, -float("inf"))
                    ps = F.softmax(ls, 1).amax(1)
                    for t in TAUS:
                        acc = ps > t
                        s[f"{tagp}tau{t}_fallback"] += (~acc).sum().item()
                        s[f"{tagp}tau{t}_error"] += (acc & ~a_in).sum().item()
                    if not tagp:
                        best = ls.amax(1)  # shortlist max, exact values
                        for k, (C, r, a) in clusters.items():
                            ub = h @ C.T + hn[:, None] * r[None] + 1e-3   # [T, k] upper bounds
                            need = ub > best[:, None]                      # clusters to open
                            # rows read = shortlist + centroids + rows of opened clusters not in shortlist
                            csize_out = torch.bincount(a[~inF], minlength=k).float()
                            rows = n + k + (need.float() @ csize_out)
                            s[f"cert{k}_rows"] += rows.sum().item()
    for n in NS:
        s = st[f"N{n}"]
        for key in list(s):
            s[key] = s[key] / npos
    res["domains"][dom] = {"positions": npos, "top1_acc": top1_true / npos, **st}
    print(dom, json.dumps(res["domains"][dom]["N8192"]), flush=True)

# ---- micro-benchmark: batch-1 head GEMV, full vs shortlist rows (bf16)
Wb = W.to(torch.bfloat16); hb = torch.randn(1, Dm, device=dev, dtype=torch.bfloat16)
bench = {}
for n in [V] + NS:
    Ws = Wb[order[:n].to(dev)].contiguous() if n < V else Wb
    for _ in range(20): y = hb @ Ws.T
    torch.cuda.synchronize(); e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(200): y = hb @ Ws.T
    e1.record(); torch.cuda.synchronize()
    bench[str(n)] = {"us": e0.elapsed_time(e1) / 200 * 1000, "MB": Ws.numel() * 2 / 1e6}
res["gemv_bench_bf16"] = bench
res["freq_top_tokens"] = [tk.decode([int(i)]) for i in order[:20]]
json.dump(res, open(out_path, "w"), indent=1)
print(json.dumps(bench))
