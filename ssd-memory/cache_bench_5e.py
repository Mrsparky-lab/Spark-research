"""Part 5e: hot rows in GPU-accessible memory, cold rows SSD -> unified staging buffer, prefetch for the next memory layer.

Compared on the same retrained model and files:
  gpu      the whole value table in GPU memory (embedding_bag), the reference for speed and exactness
  new5d    Part 5d's fastest path (fastcache.c): ids to the host, C pinned RAM cache + O_DIRECT, rows back to the GPU
  uni      this part (unicache.cu): hot rows in GPU memory (or pinned host memory read in place by the GPU, 'zc'),
           GPU-side hit/miss test, CPU reads only the missing pages (O_DIRECT) into a pinned staging buffer that the GPU
           reads directly; no host round trip when every row hits
  uni+pf   as uni, plus prefetch: an earlier hidden state is run through a later memory layer's index and the
           predicted non-hot rows' pages are read ahead into a small page store
The page cache is dropped before every timed run; every SSD read is O_DIRECT (4 KiB pages, original layout).
"""
import argparse, ctypes, json, math, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unimem import load_lib, UniLayer, UniService, bag

p = argparse.ArgumentParser()
p.add_argument("--run", default=os.path.expanduser("~/p5e/runs/M1M"))
p.add_argument("--table_dir", default=os.path.expanduser("~/p5e/table"))
p.add_argument("--data", default=os.path.expanduser("~/small-models-data/tok"))
p.add_argument("--fastlib", default=os.path.expanduser("~/p5e/code/libfastcache.so"))
p.add_argument("--unilib", default=os.path.expanduser("~/p5e/code/libunicache.so"))
p.add_argument("--dev", default="nvme0n1")
p.add_argument("--gen", type=int, default=200)
p.add_argument("--threads", type=int, default=16)
p.add_argument("--profile_seqs", type=int, default=256)
p.add_argument("--fracs", default="0.01,0.05,0.10,0.25")
p.add_argument("--out", default=os.path.expanduser("~/p5e/cache_results_5e.json"))
p.add_argument("--b1_prompts", type=int, default=8)
p.add_argument("--copy_threads", type=int, default=4)
p.add_argument("--reps", type=int, default=2)
p.add_argument("--pf_src", default="2:1,5:3", help="target_layer:source_block for prefetch")
p.add_argument("--smoke", type=int, default=0)
args = p.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
RES = {}
PF_SRC = {int(a): int(b) for a, b in (x.split(":") for x in args.pf_src.split(","))}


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
        self.pre_block = None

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
            if self.pre_block is not None:
                self.pre_block(i, x.view(Bt * T, self.d))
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
                if self.pre_block is not None:
                    self.pre_block(i, x)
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
LAYOUTS = {"orig": {}}
for i in L:
    LAYOUTS["orig"][i] = write_layout("orig", i, np.arange(NROWS, dtype=np.int64))
os.sync()
print("table files written", flush=True)


# ------------------------------------------------------------------ how well can an earlier hidden state predict a memory layer's rows?
def prefetch_recall(nseq=16):
    """Teacher-forced on validation text. For each memory layer t and each block entry s <= t, run t's index on
    rms_norm(x_s, n2_t) and measure the share of t's actually selected rows that are in the predicted set
    (all rows, and only rows outside the hot set at 10% / 25%). 'prev_token' = rows the previous token used."""
    xs = {}
    act = {}
    gf, _ = gpu_memfn(m)

    def hook(i, x):
        xs[i] = x.clone()

    def memf(i, b, idx, w):
        act[i] = idx.view(idx.shape[0], -1).clone()
        return gf(i, b, idx, w)
    out = {}
    hotsets = {}
    for t in L:
        for f in (0.10, 0.25):
            hs = torch.zeros(NROWS, dtype=torch.bool, device=dev); hs[torch.from_numpy(ROW_ORDER[t][: int(f * NROWS)]).to(dev)] = True
            hotsets[(t, f)] = hs
    acc = {}
    with torch.no_grad():
        for j in range(0, nseq, 4):
            xb = val_batch[j:j + 4, :256]
            m.pre_block = hook; m.memfn = memf
            m.forward_full(xb)
            m.pre_block = None; m.memfn = None
            for t in L:
                a = act[t]  # (N, 128)
                b = m.B[t]
                preds = {f"block{s}": m.lookup(b, F.rms_norm(xs[s], (m.d,), b["n2"], 1e-6))[0].view(a.shape[0], -1) for s in range(t + 1)}
                pt = a.view(4, 256, -1)[:, :-1].reshape(-1, a.shape[1]); at = a.view(4, 256, -1)[:, 1:].reshape(-1, a.shape[1])
                for name, pr, aa in [(k, v, a) for k, v in preds.items()] + [("prev_token", pt, at)]:
                    hit = (aa.unsqueeze(-1) == pr.unsqueeze(-2)).any(-1)  # (N, 128)
                    d = acc.setdefault((t, name), dict(all=[0, 0], cold10=[0, 0], cold25=[0, 0]))
                    d["all"][0] += int(hit.sum()); d["all"][1] += hit.numel()
                    for f, key in ((0.10, "cold10"), (0.25, "cold25")):
                        cold = ~hotsets[(t, f)][aa]
                        d[key][0] += int((hit & cold).sum()); d[key][1] += int(cold.sum())
    for (t, name), d in acc.items():
        out.setdefault(f"layer{t}", {})[name] = {k: v[0] / max(1, v[1]) for k, v in d.items()}
    return out


RES["prefetch_recall"] = prefetch_recall()
save()
print("recall", json.dumps(RES["prefetch_recall"]), flush=True)

# ------------------------------------------------------------------ unified path
ulib = load_lib(args.unilib)


class UniMem:
    def __init__(self, frac, hot_where="gpu", pf=False):
        self.U = {}
        for i in L:
            path, posarr = LAYOUTS["orig"][i]
            hot = ROW_ORDER[i][: int(round(frac * NROWS))]
            self.U[i] = UniLayer(ulib, path, m.B[i]["values"], posarr, hot, hot_where, args.threads)
        self.svc = UniService(ulib, [self.U[i] for i in L], pf)
        self.pf = pf
        self.t_fetch = 0.0; self.rows_uniq = 0

    def __call__(self, i, b, idx, w):
        rows = self.U[i].fetch(idx)
        return bag(rows, w, m.k, b["H"], m.d)

    def pre_block(self, s, x):
        for t, src in PF_SRC.items():
            if src == s and t in self.U:
                b = m.B[t]
                idx, _ = m.lookup(b, F.rms_norm(x, (m.d,), b["n2"], 1e-6))
                self.U[t].prefetch(idx)

    def stats(self):
        tot = {}
        for u in self.U.values():
            for k, v in u.stats().items():
                tot[k] = tot.get(k, 0) + v
        return tot

    def reset(self):
        for u in self.U.values():
            u.reset()

    def close(self):
        self.svc.stop()
        for u in self.U.values():
            u.close()


# ------------------------------------------------------------------ runs
def gen(B, cm=None, gpu=False, pre=None):
    if gpu:
        m.memfn, _ = gpu_memfn(m)
    else:
        m.memfn = cm
    m.pre_block = pre
    outs = []
    with torch.no_grad():
        if B == 1:
            for j in range(prompts[1].shape[0]):
                outs.append(m.generate(prompts[1][j:j + 1], args.gen))
        else:
            outs.append(m.generate(prompts[32], args.gen))
    m.memfn = None; m.pre_block = None
    return torch.cat(outs, 0)


REF = {}


def run(label, B, mode, frac=0.0, where="gpu", pf=False):
    for rep in range(args.reps if mode != "gpu" or B not in REF else 1):
        cm = None
        if mode == "new5d":
            cm = FastMem(m, "orig", 0, frac)
        elif mode == "uni":
            cm = UniMem(frac, where, pf)
            cm.reset()
        drop_caches()
        r0 = dev_read_bytes()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        toks = gen(B, cm, gpu=(mode == "gpu"), pre=(cm.pre_block if (mode == "uni" and pf) else None))
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        r1 = dev_read_bytes()
        steps = (16 + args.gen - 1) * (prompts[1].shape[0] if B == 1 else 1)
        ntok = steps * B
        r = dict(batch=B, code=mode, hot_where=(where if mode == "uni" else None), prefetch=pf, cache_frac=frac, rep=rep,
                 tokens=ntok, seconds=dt, tok_s=ntok / dt, ms_per_step=1e3 * dt / steps, ssd_bytes_per_token_sysfs=(r1 - r0) / ntok)
        if mode == "new5d":
            st = cm.stats()
            r.update(st, hit_rate=st["hits"] / max(1, st["hits"] + st["misses"]), counted_ssd_kB_per_token=st["pages_read"] * 4.096 / ntok)
            cm.close()
        elif mode == "uni":
            st = cm.stats()
            r.update(st, counted_ssd_kB_per_token=(st["d_pages_ssd"] + st["pf_pages_ssd"]) * 4.096 / ntok,
                     demand_pages_from_prefetch_share=st["d_pages_pf"] / max(1, st["d_pages_pf"] + st["d_pages_ssd"]),
                     missing_rows_per_token=st["d_rows"] / ntok, cpu_service_ms_per_step=st["d_us"] / 1e3 / steps,
                     hot_bytes=int(round(frac * NROWS)) * ROWBYTES * len(L))
            cm.close()
        if mode == "gpu" and B not in REF:
            REF[B] = toks
        else:
            r["tokens_identical_to_gpu"] = bool(torch.equal(toks, REF[B]))
        RES.setdefault("runs", {})[f"{label}#{rep}"] = r
        save()
        print(label, rep, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        torch.cuda.empty_cache()


fracs = [float(f) for f in args.fracs.split(",")]
gen(1, gpu=True)  # warm-up kernels
for B in (1, 32):
    run(f"gpu-B{B}", B, "gpu")
    run(f"gpu-B{B}-again", B, "gpu")
    run(f"uni-100pct-gpu-B{B}", B, "uni", 1.0, "gpu")
    run(f"uni-100pct-zc-B{B}", B, "uni", 1.0, "pinned")
    for frac in [0.0] + fracs:
        run(f"new5d-{int(frac*100)}pct-B{B}", B, "new5d", frac)
        run(f"uni-{int(frac*100)}pct-gpu-B{B}", B, "uni", frac, "gpu")
        run(f"uni-{int(frac*100)}pct-gpu-pf-B{B}", B, "uni", frac, "gpu", True)
        if args.smoke:
            break
    run(f"new5d-100pct-B{B}", B, "new5d", 1.0)
    run(f"uni-25pct-zc-B{B}", B, "uni", 0.25, "pinned")
    run(f"uni-25pct-zc-pf-B{B}", B, "uni", 0.25, "pinned", True)
    if args.smoke:
        break


# teacher-forced val loss: GPU table vs unified path (10% hot, prefetch on)
def vloss(memfn, pre=None):
    m.memfn = memfn; m.pre_block = pre; tot = 0.0
    with torch.no_grad():
        for j in range(0, 64, 2):
            xb = val_batch[j:j + 2]; lg = m.forward_full(xb[:, :-1])
            tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)).item()
    m.memfn = None; m.pre_block = None
    return tot / 32


g_l = vloss(gpu_memfn(m)[0])
um = UniMem(0.10, "gpu", True); u_l = vloss(um, um.pre_block); ust = um.stats(); um.close()
RES["val_loss_check"] = dict(gpu=g_l, uni10_pf=u_l, identical=(g_l == u_l), uni_stats=ust)
save()
print("val", RES["val_loss_check"], flush=True)
print("DONE", flush=True)
