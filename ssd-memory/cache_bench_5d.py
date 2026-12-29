"""Part 5d: Part 5c's RAM-cache sweep on a fully trained (130 M-token) memory model, plus a faster pinned cache path.

Old code = Part 5c's cache.c (LRU or pinned). New code = fastcache.c (pinned only, dedup in C, flat slot array).
"ram-numpy" = Part 5a's host-RAM path (np.unique + numpy gather), the 967 tok/s reference.

Part 5c notes:

The value table of the product-key memory model is read from the NVMe with O_DIRECT (page cache dropped
before every run, so the OS never serves a row). A RAM cache of 1/5/10/25% of the table sits in front of it:
  LRU     misses are inserted, least recently used evicted (warmed on separate train-split prompts first)
  pinned  the most frequently used rows/pages from a profiling pass over train-split text, fixed
Layouts of the table file (4 rows of 896 B per 4 KiB page):
  orig    row r at position r (as in Part 5a), row-granular cache
  orig-p  as orig, page-granular cache (whatever else is in the page comes along)
  freq-p  rows re-packed by profiled frequency (hottest four rows share a page), page-granular cache
  coacc-p rows re-packed greedily by profiled co-access (rows picked by the same token and head together)
Index (query projection + sub-keys) and the rest of the model stay on the GPU. Every run's generated tokens
are compared with the GPU-resident run (exactness).
"""
import argparse, ctypes, json, math, os, subprocess, time
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--run", default=os.path.expanduser("~/p5d/runs/M1M"))
p.add_argument("--table_dir", default=os.path.expanduser("~/p5d/table"))
p.add_argument("--data", default=os.path.expanduser("~/small-models-data/tok"))
p.add_argument("--lib", default=os.path.expanduser("~/p5d/code/libcache.so"))
p.add_argument("--dev", default="nvme0n1")
p.add_argument("--gen", type=int, default=200)
p.add_argument("--threads", type=int, default=16)
p.add_argument("--profile_seqs", type=int, default=256)
p.add_argument("--fracs", default="0.01,0.05,0.10,0.25")
p.add_argument("--out", default=os.path.expanduser("~/p5d/cache_results_5d.json"))
p.add_argument("--smoke", type=int, default=0)
p.add_argument("--fastlib", default=os.path.expanduser("~/p5d/code/libfastcache.so"))
p.add_argument("--b1_prompts", type=int, default=8)
p.add_argument("--copy_threads", type=int, default=4)
args = p.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
RES = {}


def save():
    tmp = args.out + ".tmp"; json.dump(RES, open(tmp, "w"), indent=1); os.replace(tmp, args.out)


def dev_read_bytes():
    return int(open(f"/sys/block/{args.dev}/stat").read().split()[2]) * 512


def drop_caches():
    subprocess.run(["sudo", "sh", "-c", "sync; echo 1 > /proc/sys/vm/drop_caches"], check=True)


def load(run):
    sd = torch.load(os.path.join(run, "ckpt.pt"), map_location="cpu")
    summ = json.load(open(os.path.join(run, "summary.json")))
    return sd, summ


class Model:
    def __init__(self, sd, summ):
        self.d = summ["dim"]; self.L = summ["layers"]; self.h = self.d // 64; self.ctx = summ["ctx"]
        self.mem_layers = summ["mem_layers"]; self.k = summ.get("mem_k", 32)
        g = lambda n: sd[n].to(dev, torch.bfloat16)
        self.tok, self.pos, self.nf = g("tok.weight"), g("pos.weight"), g("nf.g")
        self.B = []
        for i in range(self.L):
            pre = f"blocks.{i}."
            b = dict(n1=g(pre + "n1.g"), n2=g(pre + "n2.g"), qkv=g(pre + "qkv.weight"), o=g(pre + "o.weight"))
            if i in self.mem_layers:
                b["qproj"] = g(pre + "pkm.qproj.weight")
                b["keys"] = sd[pre + "pkm.keys"].to(dev, torch.float32)
                b["values"] = sd[pre + "pkm.values"].to(torch.bfloat16)  # CPU copy; moved per mode
                H, _, ns, h2 = b["keys"].shape
                b["H"], b["ns"], b["h2"] = H, ns, h2
            else:
                b["fc1"], b["fc2"] = g(pre + "fc1.weight"), g(pre + "fc2.weight")
            self.B.append(b)
        self.memfn = None
        self.stats = None

    def lookup(self, b, x):
        N = x.shape[0]; H, ns, h2, k = b["H"], b["ns"], b["h2"], self.k
        q = F.rms_norm(F.linear(x, b["qproj"]).float().view(N, H, 2, h2), (h2,), None, 1e-6)
        s = torch.einsum("nhpd,hpkd->nhpk", q, b["keys"])
        s1, i1 = s[:, :, 0].topk(k, -1); s2, i2 = s[:, :, 1].topk(k, -1)
        sc, ij = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).view(N, H, k * k).topk(k, -1)
        idx = i1.gather(-1, ij // k) * ns + i2.gather(-1, ij % k)
        return idx, F.softmax(sc, -1)

    def ffn_or_mem(self, i, b, x):  # x: (N, d) normalised
        if i not in self.mem_layers:
            return F.linear(F.gelu(F.linear(x, b["fc1"])), b["fc2"])
        idx, w = self.lookup(b, x)
        return self.memfn(i, b, idx, w)

    def forward_full(self, ids):  # teacher-forced, (Bt, T)
        Bt, T = ids.shape
        x = self.tok[ids] + self.pos[:T]
        for i, b in enumerate(self.B):
            h = F.rms_norm(x, (self.d,), b["n1"], 1e-6)
            q, kk, v = F.linear(h, b["qkv"]).split(self.d, -1)
            q, kk, v = (t.view(Bt, T, self.h, -1).transpose(1, 2) for t in (q, kk, v))
            a = F.scaled_dot_product_attention(q, kk, v, is_causal=True).transpose(1, 2).reshape(Bt, T, self.d)
            x = x + F.linear(a, b["o"])
            h = F.rms_norm(x, (self.d,), b["n2"], 1e-6).view(Bt * T, self.d)
            x = x + self.ffn_or_mem(i, b, h).view(Bt, T, self.d)
        return F.linear(F.rms_norm(x, (self.d,), self.nf, 1e-6), self.tok)

    def generate(self, prompt, n):  # prompt (Bt, P); KV-cached greedy decode
        Bt, P = prompt.shape
        K = [torch.zeros(Bt, self.h, self.ctx, 64, device=dev, dtype=torch.bfloat16) for _ in self.B]
        Vc = [torch.zeros_like(K[0]) for _ in self.B]
        out = []
        toks = prompt
        t_step = []
        for step in range(P + n - 1):
            if step < P:
                cur = prompt[:, step:step + 1]
            else:
                cur = nxt
            pos = step
            x = self.tok[cur[:, 0]] + self.pos[pos]
            for i, b in enumerate(self.B):
                h = F.rms_norm(x, (self.d,), b["n1"], 1e-6)
                q, kk, v = F.linear(h, b["qkv"]).split(self.d, -1)
                K[i][:, :, pos] = kk.view(Bt, self.h, 64); Vc[i][:, :, pos] = v.view(Bt, self.h, 64)
                a = F.scaled_dot_product_attention(q.view(Bt, self.h, 1, 64), K[i][:, :, :pos + 1], Vc[i][:, :, :pos + 1])
                x = x + F.linear(a.reshape(Bt, self.d), b["o"])
                x = x + self.ffn_or_mem(i, b, F.rms_norm(x, (self.d,), b["n2"], 1e-6))
            if step >= P - 1:
                nxt = F.linear(F.rms_norm(x, (self.d,), self.nf, 1e-6), self.tok).argmax(-1, keepdim=True)
                out.append(nxt)
        return torch.cat(out, 1)


# ------------------------------------------------------------------ C cache
lib = ctypes.CDLL(args.lib)
lib.cache_new.restype = ctypes.c_void_p
lib.cache_new.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int]
lib.cache_preload.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
lib.cache_fetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
lib.cache_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.cache_reset_stats.argtypes = [ctypes.c_void_p]
lib.cache_free.argtypes = [ctypes.c_void_p]


class CacheMem:
    """memfn: unique row ids -> C cache (RAM hit or O_DIRECT SSD page read) -> GPU -> same embedding_bag."""
    def __init__(self, m, layout, page_mode, policy, frac):
        self.m = m; self.h = {}
        self.rowbytes = ROWBYTES
        for i in m.mem_layers:
            path, posarr = LAYOUTS[layout][i]
            nunits = NPAGES if page_mode else NROWS
            nslots = int(round(frac * nunits))
            h = lib.cache_new(path.encode(), NROWS, ROWBYTES, RPP, posarr.ctypes.data, page_mode, policy, nslots, args.threads)
            assert h
            if policy == 1 and nslots:
                order = PAGE_ORDER[layout][i] if page_mode else ROW_ORDER[i]
                order = np.ascontiguousarray(order[:nslots], dtype=np.int64)
                assert lib.cache_preload(h, order.ctypes.data, order.size) == 0
            self.h[i] = h
        self.pin = torch.empty(1 << 26, dtype=torch.uint8).pin_memory()
        self.t_fetch = 0.0; self.rows_uniq = 0

    def __call__(self, i, b, idx, w):
        idx_c = idx.cpu().numpy().reshape(-1)
        t1 = time.perf_counter()
        uniq, inv = np.unique(idx_c, return_inverse=True)
        U = uniq.size
        stage = self.pin[:U * self.rowbytes].numpy()
        uq = np.ascontiguousarray(uniq, dtype=np.int64)
        assert lib.cache_fetch(self.h[i], uq.ctypes.data, U, stage.ctypes.data) == 0
        self.t_fetch += time.perf_counter() - t1; self.rows_uniq += U
        rows = self.pin[:U * self.rowbytes].to(dev, non_blocking=True).view(torch.bfloat16).view(U, -1)
        inv_t = torch.from_numpy(inv.reshape(idx.shape)).to(dev, non_blocking=True)
        k = self.m.k
        o = F.embedding_bag(inv_t.view(-1, k), rows, per_sample_weights=w.view(-1, k).to(torch.bfloat16), mode="sum")
        return o.view(-1, b["H"], self.m.d).sum(1)

    def stats(self):
        tot = np.zeros(3, np.int64)
        for h in self.h.values():
            o = (ctypes.c_long * 3)(); lib.cache_stats(h, o); tot += np.array(o[:])
        return dict(hits=int(tot[0]), misses=int(tot[1]), pages_read=int(tot[2]))

    def reset(self):
        self.t_fetch = 0.0; self.rows_uniq = 0
        for h in self.h.values():
            lib.cache_reset_stats(h)

    def close(self):
        for h in self.h.values():
            lib.cache_free(h)


flib = ctypes.CDLL(args.fastlib)
flib.fc_new.restype = ctypes.c_void_p
flib.fc_new.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int]
flib.fc_preload.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
flib.fc_fetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
flib.fc_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
flib.fc_reset_stats.argtypes = [ctypes.c_void_p]
flib.fc_free.argtypes = [ctypes.c_void_p]


class FastMem:
    """New code: pinned cache, dedup + inverse in C (no np.unique), flat slot array, preallocated pinned buffers."""
    def __init__(self, m, layout, page_mode, frac):
        self.m = m; self.h = {}; self.rowbytes = ROWBYTES
        for i in m.mem_layers:
            path, posarr = LAYOUTS[layout][i]
            nunits = NPAGES if page_mode else NROWS
            nslots = int(round(frac * nunits))
            h = flib.fc_new(path.encode(), NROWS, ROWBYTES, RPP, posarr.ctypes.data, page_mode, nslots, args.threads, args.copy_threads)
            assert h
            if nslots:
                order = PAGE_ORDER[layout][i] if page_mode else ROW_ORDER[i]
                order = np.ascontiguousarray(order[:nslots], dtype=np.int64)
                assert flib.fc_preload(h, order.ctypes.data, order.size) == 0
            self.h[i] = h
        self.pin = torch.empty(1 << 26, dtype=torch.uint8).pin_memory()
        self.pin_ptr = self.pin.data_ptr()
        self.inv = torch.empty(1 << 16, dtype=torch.int32).pin_memory()
        self.idx_host = torch.empty(1 << 16, dtype=torch.int64).pin_memory()
        self.t_fetch = 0.0; self.rows_uniq = 0

    def __call__(self, i, b, idx, w):
        n = idx.numel()
        ih = self.idx_host[:n]
        ih.copy_(idx.view(-1))  # D2H into pinned memory; synchronises with the GPU index lookup
        t1 = time.perf_counter()
        U = flib.fc_fetch(self.h[i], ih.data_ptr(), n, self.pin_ptr, self.inv.data_ptr())
        assert U > 0, U
        self.t_fetch += time.perf_counter() - t1; self.rows_uniq += U
        rows = self.pin[:U * self.rowbytes].to(dev, non_blocking=True).view(torch.bfloat16).view(U, -1)
        inv_t = self.inv[:n].to(dev, non_blocking=True).view(idx.shape)
        k = self.m.k
        o = F.embedding_bag(inv_t.view(-1, k), rows, per_sample_weights=w.view(-1, k).to(torch.bfloat16), mode="sum")
        return o.view(-1, b["H"], self.m.d).sum(1)

    def stats(self):
        tot = np.zeros(3, np.int64)
        for h in self.h.values():
            o = (ctypes.c_long * 3)(); flib.fc_stats(h, o); tot += np.array(o[:])
        return dict(hits=int(tot[0]), misses=int(tot[1]), pages_read=int(tot[2]))

    def reset(self):
        self.t_fetch = 0.0; self.rows_uniq = 0
        for h in self.h.values():
            flib.fc_reset_stats(h)

    def close(self):
        for h in self.h.values():
            flib.fc_free(h)


class NumpyRam:
    """Part 5a's host-RAM path: np.unique + numpy gather from the whole table in RAM."""
    def __init__(self, m):
        self.m = m; self.ram = {i: m.B[i]["values"].contiguous().view(torch.int16).numpy().view(np.uint8) for i in m.mem_layers}
        self.pin = torch.empty(1 << 26, dtype=torch.uint8).pin_memory(); self.t_fetch = 0.0; self.rows_uniq = 0

    def __call__(self, i, b, idx, w):
        idx_c = idx.cpu().numpy().reshape(-1)
        t1 = time.perf_counter()
        uniq, inv = np.unique(idx_c, return_inverse=True); U = uniq.size
        self.pin[:U * ROWBYTES].numpy().reshape(U, ROWBYTES)[:] = self.ram[i][uniq]
        self.t_fetch += time.perf_counter() - t1; self.rows_uniq += U
        rows = self.pin[:U * ROWBYTES].to(dev, non_blocking=True).view(torch.bfloat16).view(U, -1)
        inv_t = torch.from_numpy(inv.reshape(idx.shape)).to(dev, non_blocking=True)
        k = self.m.k
        o = F.embedding_bag(inv_t.view(-1, k), rows, per_sample_weights=w.view(-1, k).to(torch.bfloat16), mode="sum")
        return o.view(-1, b["H"], self.m.d).sum(1)

    def stats(self):
        return dict(hits=0, misses=0, pages_read=0)

    def reset(self):
        self.t_fetch = 0.0; self.rows_uniq = 0

    def close(self):
        pass


def gpu_memfn(m):
    vals = {i: m.B[i]["values"].to(dev) for i in m.mem_layers}

    def f(i, b, idx, w):
        o = F.embedding_bag(idx.view(-1, m.k), vals[i], per_sample_weights=w.view(-1, m.k).to(torch.bfloat16), mode="sum")
        return o.view(-1, b["H"], m.d).sum(1)
    return f, vals


# ------------------------------------------------------------------ data, model
val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
train = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
rs = np.random.RandomState(0)
vo = rs.randint(0, len(val) - 300, 64)
val_batch = torch.from_numpy(np.stack([val[o:o + 257].astype(np.int64) for o in vo])).to(dev)
prompts = {1: torch.from_numpy(np.stack([val[o:o + 16].astype(np.int64) for o in rs.randint(0, len(val) - 300, args.b1_prompts)])).to(dev),
           32: torch.from_numpy(np.stack([val[o:o + 16].astype(np.int64) for o in rs.randint(0, len(val) - 300, 32)])).to(dev)}
trs = np.random.RandomState(7)
warm_prompts = torch.from_numpy(np.stack([train[o:o + 16].astype(np.int64) for o in trs.randint(0, len(train) - 300, 32)])).to(dev)
prof_offs = trs.randint(0, len(train) - 300, args.profile_seqs)

sd, summ = load(args.run)
m = Model(sd, summ)
L = m.mem_layers
NROWS = m.B[L[0]]["values"].shape[0]; ROWBYTES = m.B[L[0]]["values"].shape[1] * 2; RPP = 4096 // ROWBYTES
NPAGES = (NROWS + RPP - 1) // RPP
RES["config"] = dict(run=summ.get("name"), tokens_trained=summ.get("tokens"), final_val_loss=summ.get("final_val_loss"),
                     rows_per_layer=NROWS, rowbytes=ROWBYTES, rows_per_page=RPP, pages_per_layer=NPAGES, threads=args.threads)

# ------------------------------------------------------------------ profile on train-split text (teacher-forced)
trace = {i: [] for i in L}


def trace_memfn(f):
    def g(i, b, idx, w):
        trace[i].append(idx.view(-1, b["H"], m.k).cpu().numpy().astype(np.int32))
        return f(i, b, idx, w)
    return g


gf, _ = gpu_memfn(m)
m.memfn = trace_memfn(gf)
with torch.no_grad():
    for j in range(0, args.profile_seqs, 16):
        xb = torch.from_numpy(np.stack([train[o:o + 256].astype(np.int64) for o in prof_offs[j:j + 16]])).to(dev)
        m.forward_full(xb)
m.memfn = None
ROW_ORDER, FREQ = {}, {}
skew = {}
for i in L:
    tr = np.concatenate(trace[i])  # (tokens, H, k)
    trace[i] = tr
    cnt = np.bincount(tr.reshape(-1), minlength=NROWS)
    FREQ[i] = cnt
    order = np.argsort(-cnt, kind="stable")
    ROW_ORDER[i] = order
    cs = np.cumsum(cnt[order]) / cnt.sum()
    skew[f"layer{i}"] = dict(lookups=int(cnt.sum()), touched_frac=float((cnt > 0).mean()),
                            **{f"top{int(f*100)}pct_share": float(cs[int(f * NROWS) - 1]) for f in (0.01, 0.05, 0.10, 0.25)})
RES["profile_skew_train_split"] = dict(tokens=int(trace[L[0]].shape[0]), **skew)
save()
print("skew", skew, flush=True)


# ------------------------------------------------------------------ layouts
def coaccess_order(i):
    """Greedy page packing: hottest unplaced row starts a page, then its most co-accessed unplaced partners
    (same token, same head) fill it; leftovers by frequency."""
    tr = trace[i][: min(8192, trace[i].shape[0])]
    a, bb = np.triu_indices(m.k, 1)
    pa = tr[:, :, a].reshape(-1).astype(np.int64); pb = tr[:, :, bb].reshape(-1).astype(np.int64)
    lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
    key = lo * NROWS + hi
    uk, uc = np.unique(key, return_counts=True)
    keep = uc >= 2
    uk, uc = uk[keep], uc[keep]
    x, y = uk // NROWS, uk % NROWS
    src = np.concatenate([x, y]); dst = np.concatenate([y, x]); c = np.concatenate([uc, uc])
    o = np.lexsort((-c, src)); src, dst = src[o], dst[o]
    start = np.searchsorted(src, np.arange(NROWS + 1))
    placed = np.zeros(NROWS, bool); out = []
    hot = ROW_ORDER[i][FREQ[i][ROW_ORDER[i]] > 0]
    for r in hot:
        if placed[r]:
            continue
        page = [r]; placed[r] = True
        for q in dst[start[r]:start[r + 1]]:
            if len(page) == RPP:
                break
            if not placed[q]:
                page.append(q); placed[q] = True
        out.extend(page)
        # pad an incomplete page with the next hottest unplaced rows (handled naturally by the loop order)
    rest = np.nonzero(~placed)[0]
    order = np.concatenate([np.array(out, np.int64), rest])
    return order, dict(pairs_counted=int(key.size), pairs_kept=int(uk.size))


def write_layout(name, i, order):
    """order[pos] = logical row stored at physical position pos."""
    vals = m.B[i]["values"].contiguous().view(torch.int16).numpy().view(np.uint8)
    buf = np.zeros((NPAGES, 4096), np.uint8)
    perm = vals[order]
    full = NROWS // RPP
    buf[:full, :RPP * ROWBYTES] = perm[:full * RPP].reshape(full, RPP * ROWBYTES)
    path = os.path.join(args.table_dir, f"{name}_layer{i}.bin")
    buf.tofile(path)
    posarr = np.empty(NROWS, np.int32); posarr[order] = np.arange(NROWS, dtype=np.int32)
    return path, posarr


os.makedirs(args.table_dir, exist_ok=True)
LAYOUTS = {"orig": {}, "freq": {}, "coacc": {}}
PAGE_ORDER = {"orig": {}, "freq": {}, "coacc": {}}
RES["layouts"] = {}
for i in L:
    ident = np.arange(NROWS, dtype=np.int64)
    LAYOUTS["orig"][i] = write_layout("orig", i, ident)
    LAYOUTS["freq"][i] = write_layout("freq", i, ROW_ORDER[i])
    t0 = time.time(); co, info = coaccess_order(i)
    LAYOUTS["coacc"][i] = write_layout("coacc", i, co)
    RES["layouts"][f"coacc_layer{i}"] = dict(build_s=time.time() - t0, **info)
    for name in LAYOUTS:
        pos = LAYOUTS[name][i][1]
        pc = np.bincount(pos // RPP, weights=FREQ[i], minlength=NPAGES)  # profiled hits per physical page
        PAGE_ORDER[name][i] = np.argsort(-pc, kind="stable")
        # static over-read estimate on the profile: rows used per page read, if each token read its pages
    print("layout", i, "done", flush=True)
os.sync()
save()


# ------------------------------------------------------------------ runs
def gen(B, cm=None, gpu=False):
    if gpu:
        m.memfn, _ = gpu_memfn(m)
    else:
        m.memfn = cm
    outs = []
    with torch.no_grad():
        if B == 1:
            for j in range(prompts[1].shape[0]):
                outs.append(m.generate(prompts[1][j:j + 1], args.gen))
        else:
            outs.append(m.generate(prompts[32], args.gen))
    m.memfn = None
    return torch.cat(outs, 0)


REF = {}


def run(label, B, layout=None, page_mode=0, policy=0, frac=0.0, mode="cache"):
    cm = None
    if mode == "fast":
        cm = FastMem(m, layout, page_mode, frac)
    elif mode == "numpy":
        cm = NumpyRam(m)
    if mode == "cache":
        cm = CacheMem(m, layout, page_mode, policy, frac)
        if policy == 0 and frac > 0:  # warm LRU on separate train-split prompts
            m.memfn = cm
            with torch.no_grad():
                m.generate(warm_prompts, args.gen)
            m.memfn = None
        cm.reset()
    drop_caches()
    r0 = dev_read_bytes()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    toks = gen(B, cm, gpu=(mode == "gpu"))
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    r1 = dev_read_bytes()
    steps = (16 + args.gen - 1) * (prompts[1].shape[0] if B == 1 else 1)
    ntok = steps * B
    r = dict(batch=B, layout=layout, page_granular=bool(page_mode), policy=(["lru", "pinned"][policy] if mode == "cache" else ("pinned" if mode == "fast" else None)), code=mode,
             cache_frac=frac, tokens=ntok, seconds=dt, tok_s=ntok / dt, ms_per_step=1e3 * dt / steps,
             ssd_bytes_per_token=(r1 - r0) / ntok)
    if cm:
        st = cm.stats()
        nunits = NPAGES if page_mode else NROWS
        r.update(st, hit_rate=st["hits"] / max(1, st["hits"] + st["misses"]), ms_fetch_per_step=1e3 * cm.t_fetch / steps,
                 unique_rows_per_token=cm.rows_uniq / ntok, pages_read_per_token=st["pages_read"] / ntok,
                 counted_ssd_bytes_per_token=st["pages_read"] * 4096 / ntok,
                 cache_ram_bytes=int(round(frac * nunits)) * (4096 if page_mode else ROWBYTES) * len(L))
        cm.close()
    if mode == "gpu":
        REF[B] = toks
    else:
        r["tokens_identical_to_gpu"] = bool(torch.equal(toks, REF[B]))
    RES.setdefault("runs", {})[label] = r
    save()
    print(label, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("hits", "misses")}, flush=True)
    torch.cuda.empty_cache()


fracs = [float(f) for f in args.fracs.split(",")]
gen(1, gpu=True)  # warm-up kernels
for B in (1, 32):
    run(f"gpu-B{B}", B, mode="gpu")
    run(f"ram-numpy-B{B}", B, mode="numpy")
    # new code first (pinned only): no cache, sweep, whole table
    run(f"new-ssd-nocache-orig-row-B{B}", B, "orig", 0, 1, 0.0, mode="fast")
    for frac in fracs + [1.0]:
        run(f"new-pinned-{int(frac*100)}pct-orig-row-B{B}", B, "orig", 0, 1, frac, mode="fast")
        if frac < 1.0:
            run(f"new-pinned-{int(frac*100)}pct-freq-page-B{B}", B, "freq", 1, 1, frac, mode="fast")
    # old code (Part 5c cache.c), same grid as 5c
    run(f"ssd-nocache-B{B}", B, layout="orig", frac=0.0)
    run(f"ram100-B{B}", B, layout="orig", policy=1, frac=1.0)
    for frac in fracs:
        for policy in (0, 1):
            pol = ["lru", "pinned"][policy]
            run(f"{pol}-{int(frac*100)}pct-orig-row-B{B}", B, "orig", 0, policy, frac)
            run(f"{pol}-{int(frac*100)}pct-orig-page-B{B}", B, "orig", 1, policy, frac)
            run(f"{pol}-{int(frac*100)}pct-freq-page-B{B}", B, "freq", 1, policy, frac)
            run(f"{pol}-{int(frac*100)}pct-coacc-page-B{B}", B, "coacc", 1, policy, frac)
            if args.smoke:
                break
        if args.smoke:
            break

# packing without a cache: SSD pages per token with each layout (the 4.6x over-read)
for lay in ("orig", "freq", "coacc"):
    run(f"ssd-nocache-{lay}-B1", 1, layout=lay, page_mode=1, frac=0.0)
    run(f"ssd-nocache-{lay}-B32", 32, layout=lay, page_mode=1, frac=0.0)

# teacher-forced val loss: GPU vs a cached SSD config
def vloss(memfn):
    m.memfn = memfn; tot = 0.0
    with torch.no_grad():
        for j in range(0, 64, 2):  # 2 sequences per call keeps unique pages per call under the staging size
            xb = val_batch[j:j + 2]; lg = m.forward_full(xb[:, :-1])
            tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)).item()
    m.memfn = None
    return tot / 32


g_l = vloss(gpu_memfn(m)[0])
cm = CacheMem(m, "coacc", 1, 0, 0.10); c_l = vloss(cm); cm.close()
fm = FastMem(m, "freq", 1, 0.10); f_l = vloss(fm); fm.close()
RES["val_loss_check"] = dict(gpu=g_l, lru10_coacc_page_ssd=c_l, new_pinned10_freq_page_ssd=f_l, identical=(g_l == c_l == f_l))
save()
print("val", RES["val_loss_check"], flush=True)
print("DONE", flush=True)
