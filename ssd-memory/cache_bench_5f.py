"""Part 5f: asynchronous SSD miss reads for the 5e unified-memory path.

Compared on the same retrained model, files and hot sets (all on one Spark, page cache dropped before every timed run,
every SSD read O_DIRECT, original layout):
  gpu        whole value table in GPU memory, plain embedding_bag (the 5a-5e reference for speed and exactness)
  uni5e      Part 5e's path (unicache.cu): GPU hit test; misses read by a 16-thread OpenMP team of blocking preads
  uni5f      this part (unicache5f.cu): same GPU side; misses of a request submitted together through io_uring
             (one read per missing 4 KiB page, all in flight at once); the service thread overlaps requests
  +ra-far    5f + read-ahead from an earlier block (5e predictor): layer 2 from block 1's input, layer 5 from block 3's
  +ra-near   5f + read-ahead one sub-layer early: layer 2 from block 2's input, layer 5 from block 4's input
  2s         batch 32 split into two micro-batches of 16 on two CUDA streams, so one micro-batch's GPU work overlaps
             the other's SSD wait (reference for exactness: gpu table with the same split)
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unimem5f import load_lib, UniLayer, UniService, bag, layer_stats

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--table_dir", required=True)
p.add_argument("--data", default=os.path.expanduser("~/small-models-data/tok"))
p.add_argument("--lib5e", required=True)
p.add_argument("--lib5f", required=True)
p.add_argument("--dev", default="nvme0n1")
p.add_argument("--gen", type=int, default=200)
p.add_argument("--threads", type=int, default=16)
p.add_argument("--profile_seqs", type=int, default=256)
p.add_argument("--fracs", default="0,0.01,0.05,0.10,0.25")
p.add_argument("--out", required=True)
p.add_argument("--b1_prompts", type=int, default=8)
p.add_argument("--reps", type=int, default=2)
p.add_argument("--pf_inflight", type=int, default=512)
p.add_argument("--smoke", type=int, default=0)
args = p.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
RES = {}
RA = {"far": {2: 1, 5: 3}, "near": {2: 2, 5: 4}}


def save():
    tmp = args.out + ".tmp"; json.dump(RES, open(tmp, "w"), indent=1); os.replace(tmp, args.out)


def dev_read_bytes():
    return int(open(f"/sys/block/{args.dev}/stat").read().split()[2]) * 512


def drop_caches():
    subprocess.run(["sudo", "-n", "sh", "-c", "sync; echo 1 > /proc/sys/vm/drop_caches"], check=True)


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
                b["values"] = sd[pre + "pkm.values"].to(torch.bfloat16)
                H, _, ns, h2 = b["keys"].shape
                b["H"], b["ns"], b["h2"] = H, ns, h2
            else:
                b["fc1"], b["fc2"] = g(pre + "fc1.weight"), g(pre + "fc2.weight")
            self.B.append(b)

    def lookup(self, b, x):
        N = x.shape[0]; H, ns, h2, k = b["H"], b["ns"], b["h2"], self.k
        q = F.rms_norm(F.linear(x, b["qproj"]).float().view(N, H, 2, h2), (h2,), None, 1e-6)
        s = torch.einsum("nhpd,hpkd->nhpk", q, b["keys"])
        s1, i1 = s[:, :, 0].topk(k, -1); s2, i2 = s[:, :, 1].topk(k, -1)
        sc, ij = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).view(N, H, k * k).topk(k, -1)
        idx = i1.gather(-1, ij // k) * ns + i2.gather(-1, ij % k)
        return idx, F.softmax(sc, -1)

    def ffn_or_mem(self, i, b, x, memfn):
        if i not in self.mem_layers:
            return F.linear(F.gelu(F.linear(x, b["fc1"])), b["fc2"])
        idx, w = self.lookup(b, x)
        return memfn(i, b, idx, w)

    def forward_full(self, ids, memfn, trace=None):
        Bt, T = ids.shape
        x = self.tok[ids] + self.pos[:T]
        for i, b in enumerate(self.B):
            h = F.rms_norm(x, (self.d,), b["n1"], 1e-6)
            q, kk, v = F.linear(h, b["qkv"]).split(self.d, -1)
            q, kk, v = (t.view(Bt, T, self.h, -1).transpose(1, 2) for t in (q, kk, v))
            a = F.scaled_dot_product_attention(q, kk, v, is_causal=True).transpose(1, 2).reshape(Bt, T, self.d)
            x = x + F.linear(a, b["o"])
            h = F.rms_norm(x, (self.d,), b["n2"], 1e-6).view(Bt * T, self.d)
            x = x + self.ffn_or_mem(i, b, h, memfn).view(Bt, T, self.d)
        return F.linear(F.rms_norm(x, (self.d,), self.nf, 1e-6), self.tok)

    # one decode step of one block for one (micro-)batch; state = dict(x, K, V)
    def block_step(self, i, b, st, pos, memfn, pre):
        x = st["x"]; Bt = x.shape[0]
        if pre is not None:
            pre(i, x)
        h = F.rms_norm(x, (self.d,), b["n1"], 1e-6)
        q, kk, v = F.linear(h, b["qkv"]).split(self.d, -1)
        st["K"][i][:, :, pos] = kk.view(Bt, self.h, 64); st["V"][i][:, :, pos] = v.view(Bt, self.h, 64)
        a = F.scaled_dot_product_attention(q.view(Bt, self.h, 1, 64), st["K"][i][:, :, :pos + 1], st["V"][i][:, :, :pos + 1])
        x = x + F.linear(a.reshape(Bt, self.d), b["o"])
        st["x"] = x + self.ffn_or_mem(i, b, F.rms_norm(x, (self.d,), b["n2"], 1e-6), memfn)

    def generate(self, prompt, n, memfns, pres):
        """Greedy KV-cached decode. len(memfns) micro-batches, each on its own CUDA stream when > 1."""
        S = len(memfns); Bt, P = prompt.shape; mb = Bt // S
        main = torch.cuda.current_stream()
        streams = [main] if S == 1 else [torch.cuda.Stream() for _ in range(S)]
        sts = []
        for s in range(S):
            streams[s].wait_stream(main)
            with torch.cuda.stream(streams[s]):
                K = [torch.zeros(mb, self.h, self.ctx, 64, device=dev, dtype=torch.bfloat16) for _ in self.B]
                sts.append(dict(K=K, V=[torch.zeros_like(K[0]) for _ in self.B], pr=prompt[s * mb:(s + 1) * mb], out=[], nxt=None))
        for step in range(P + n - 1):
            for s in range(S):
                with torch.cuda.stream(streams[s]):
                    st = sts[s]
                    cur = st["pr"][:, step] if step < P else st["nxt"][:, 0]
                    st["x"] = self.tok[cur] + self.pos[step]
            for i, b in enumerate(self.B):
                for s in range(S):
                    with torch.cuda.stream(streams[s]):
                        self.block_step(i, b, sts[s], step, memfns[s], pres[s])
            if step >= P - 1:
                for s in range(S):
                    with torch.cuda.stream(streams[s]):
                        st = sts[s]
                        st["nxt"] = F.linear(F.rms_norm(st["x"], (self.d,), self.nf, 1e-6), self.tok).argmax(-1, keepdim=True)
                        st["out"].append(st["nxt"])
        for s in range(S):
            main.wait_stream(streams[s])
        return torch.cat([torch.cat(st["out"], 1) for st in sts], 0)


# ------------------------------------------------------------------ data, model
val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
train = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
rs = np.random.RandomState(0)  # same prompts / validation slice as 5e
vo = rs.randint(0, len(val) - 300, 64)
val_batch = torch.from_numpy(np.stack([val[o:o + 257].astype(np.int64) for o in vo])).to(dev)
prompts = {1: torch.from_numpy(np.stack([val[o:o + 16].astype(np.int64) for o in rs.randint(0, len(val) - 300, args.b1_prompts)])).to(dev),
           32: torch.from_numpy(np.stack([val[o:o + 16].astype(np.int64) for o in rs.randint(0, len(val) - 300, 32)])).to(dev)}
trs = np.random.RandomState(7)
_ = trs.randint(0, len(train) - 300, 32)
prof_offs = trs.randint(0, len(train) - 300, args.profile_seqs)

sd = torch.load(os.path.join(args.run, "ckpt.pt"), map_location="cpu")
summ = json.load(open(os.path.join(args.run, "summary.json")))
m = Model(sd, summ); del sd
L = m.mem_layers
NROWS = m.B[L[0]]["values"].shape[0]; ROWBYTES = m.B[L[0]]["values"].shape[1] * 2; RPP = 4096 // ROWBYTES
NPAGES = (NROWS + RPP - 1) // RPP
RES["config"] = dict(run=summ.get("name"), tokens_trained=summ.get("tokens"), final_val_loss=summ.get("final_val_loss"),
                     rows_per_layer=NROWS, rowbytes=ROWBYTES, rows_per_page=RPP, pages_per_layer=NPAGES,
                     threads_5e=args.threads, pf_inflight_5f=args.pf_inflight)
GV = {i: m.B[i]["values"].to(dev) for i in L}


def gpu_memfn(i, b, idx, w):
    o = F.embedding_bag(idx.view(-1, m.k), GV[i], per_sample_weights=w.view(-1, m.k).to(torch.bfloat16), mode="sum")
    return o.view(-1, b["H"], m.d).sum(1)


# ------------------------------------------------------------------ profile on train-split text -> pinned hot sets
trace = {i: [] for i in L}


def trace_memfn(i, b, idx, w):
    trace[i].append(idx.view(-1).cpu().numpy().astype(np.int32))
    return gpu_memfn(i, b, idx, w)


with torch.no_grad():
    for j in range(0, args.profile_seqs, 16):
        xb = torch.from_numpy(np.stack([train[o:o + 256].astype(np.int64) for o in prof_offs[j:j + 16]])).to(dev)
        m.forward_full(xb, trace_memfn)
ROW_ORDER, skew = {}, {}
for i in L:
    cnt = np.bincount(np.concatenate(trace[i]), minlength=NROWS)
    order = np.argsort(-cnt, kind="stable"); ROW_ORDER[i] = order
    cs = np.cumsum(cnt[order]) / cnt.sum()
    skew[f"layer{i}"] = dict(lookups=int(cnt.sum()), touched_frac=float((cnt > 0).mean()),
                            **{f"top{int(f*100)}pct_share": float(cs[int(f * NROWS) - 1]) for f in (0.01, 0.05, 0.10, 0.25)})
del trace
RES["profile_skew_train_split"] = skew
save()
print("skew", skew, flush=True)

# ------------------------------------------------------------------ table files (original layout, 4 rows per 4 KiB page)
os.makedirs(args.table_dir, exist_ok=True)
FILES = {}
for i in L:
    vals = m.B[i]["values"].contiguous().view(torch.int16).numpy().view(np.uint8)
    buf = np.zeros((NPAGES, 4096), np.uint8); full = NROWS // RPP
    buf[:full, :RPP * ROWBYTES] = vals[:full * RPP].reshape(full, RPP * ROWBYTES)
    path = os.path.join(args.table_dir, f"orig_layer{i}.bin"); buf.tofile(path); del buf
    FILES[i] = (path, np.arange(NROWS, dtype=np.int32))
os.sync()
print("table files written", flush=True)

# ------------------------------------------------------------------ SSD read paths
LIBS = {"5e": load_lib(args.lib5e, False), "5f": load_lib(args.lib5f, True)}
LIBS["5f"].uc_config(args.pf_inflight, 0)


class UniMem:
    """All UniLayer instances (memory layers x micro-batches) on one service thread."""
    def __init__(self, lib, frac, nsplit=1, ra=None):
        self.U = [{} for _ in range(nsplit)]
        for s in range(nsplit):
            for i in L:
                hot = ROW_ORDER[i][: int(round(frac * NROWS))]
                self.U[s][i] = UniLayer(lib, FILES[i][0], m.B[i]["values"], FILES[i][1], hot, "gpu", args.threads)
        self.all = [u for d in self.U for u in d.values()]
        for u in self.all:
            u.reset()
        self.svc = UniService(lib, self.all, ra is not None)
        self.ra = RA[ra] if ra else None

    def memfn(self, s):
        return lambda i, b, idx, w: bag(self.U[s][i].fetch(idx), w, m.k, b["H"], m.d)

    def pre(self, s):
        if self.ra is None:
            return None

        def f(blk, x):
            for t, src in self.ra.items():
                if src == blk:
                    b = m.B[t]
                    self.U[s][t].prefetch(m.lookup(b, F.rms_norm(x, (m.d,), b["n2"], 1e-6))[0])
        return f

    def stats(self):
        tot = {}
        for u in self.all:
            for k, v in layer_stats(u).items():
                tot[k] = tot.get(k, 0) + v
        return tot

    def close(self):
        self.svc.stop()
        for u in self.all:
            u.close()


def gen(B, memfns, pres):
    outs = []
    with torch.no_grad():
        if B == 1:
            for j in range(prompts[1].shape[0]):
                outs.append(m.generate(prompts[1][j:j + 1], args.gen, memfns, pres))
        else:
            outs.append(m.generate(prompts[32], args.gen, memfns, pres))
    return torch.cat(outs, 0)


REF = {}


def run(label, B, lib=None, frac=0.0, nsplit=1, ra=None, reps=None):
    for rep in range(reps or args.reps):
        cm = None
        if lib is None:
            memfns, pres = [gpu_memfn] * nsplit, [None] * nsplit
        else:
            cm = UniMem(LIBS[lib], frac, nsplit, ra)
            memfns, pres = [cm.memfn(s) for s in range(nsplit)], [cm.pre(s) for s in range(nsplit)]
        drop_caches()
        r0 = dev_read_bytes()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        toks = gen(B, memfns, pres)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        r1 = dev_read_bytes()
        steps = (16 + args.gen - 1) * (prompts[1].shape[0] if B == 1 else 1)
        ntok = steps * B
        r = dict(batch=B, lib=lib or "gpu-table", cache_frac=frac, split=nsplit, readahead=ra, rep=rep, tokens=ntok, seconds=dt,
                 tok_s=ntok / dt, ms_per_step=1e3 * dt / steps, ssd_kB_per_token_sysfs=(r1 - r0) / ntok / 1e3)
        if cm is not None:
            st = cm.stats(); cm.close()
            r.update(st, counted_ssd_kB_per_token=(st["d_pages_ssd"] + st["pf_pages_ssd"]) * 4.096 / ntok,
                     demand_pages_from_readahead_share=st["d_pages_pf"] / max(1, st["d_pages_pf"] + st["d_pages_ssd"]),
                     missing_rows_per_token=st["d_rows"] / ntok, service_ms_per_step=st["d_us"] / 1e3 / steps,
                     hot_bytes=int(round(frac * NROWS)) * ROWBYTES * len(L))
        key = (B, nsplit)
        if lib is None and key not in REF:
            REF[key] = toks
        r["tokens_identical_to_gpu_table"] = bool(torch.equal(toks, REF[key]))
        if nsplit > 1:
            r["tokens_identical_to_unsplit_gpu_table"] = bool(torch.equal(toks, REF[(B, 1)]))
        RES.setdefault("runs", {})[f"{label}#{rep}"] = r
        save()
        print(label, rep, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        torch.cuda.empty_cache()


fracs = [float(f) for f in args.fracs.split(",")]
gen(1, [gpu_memfn], [None])  # warm-up
for B in (1, 32):
    run(f"gpu-B{B}", B, reps=3)
    for lib in ("5e", "5f"):
        run(f"{lib}-100pct-B{B}", B, lib, 1.0)
    if B == 32:
        run("gpu-2s-B32", 32, nsplit=2, reps=3)
        run("5f-100pct-2s-B32", 32, "5f", 1.0, nsplit=2)
    for frac in fracs:
        pc = f"{frac*100:g}pct"
        run(f"5e-{pc}-B{B}", B, "5e", frac)
        run(f"5f-{pc}-B{B}", B, "5f", frac)
        run(f"5f-{pc}-ra-far-B{B}", B, "5f", frac, ra="far")
        run(f"5f-{pc}-ra-near-B{B}", B, "5f", frac, ra="near")
        if B == 32:
            run(f"5f-{pc}-2s-B32", 32, "5f", frac, nsplit=2)
            run(f"5f-{pc}-2s-ra-near-B32", 32, "5f", frac, nsplit=2, ra="near")
        if args.smoke:
            break
    if args.smoke and B == 1:
        continue


# teacher-forced val loss: GPU table vs 5f with 10% hot and read-ahead on
def vloss(memfn):
    tot = 0.0
    with torch.no_grad():
        for j in range(0, 64, 2):
            xb = val_batch[j:j + 2]; lg = m.forward_full(xb[:, :-1], memfn)
            tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)).item()
    return tot / 32


g_l = vloss(gpu_memfn)
um = UniMem(LIBS["5f"], 0.10, 1, None); u_l = vloss(um.memfn(0)); ust = um.stats(); um.close()
RES["val_loss_check"] = dict(gpu=g_l, uni5f_10pct=u_l, identical=(g_l == u_l), stats=ust)
save()
print("val", RES["val_loss_check"], flush=True)
print("DONE", flush=True)
