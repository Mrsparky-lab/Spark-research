"""Part 5a serving benchmark: product-key memory table in GPU memory / host RAM / on the NVMe SSD.

Index (query projection + sub-keys) and the rest of the model stay on the GPU; only the value
table moves. Modes:
  gpu       value table resident in GPU memory (embedding_bag), the in-memory reference
  ram       value table in host RAM (numpy), rows gathered on the CPU and copied to the GPU
  ssd-cold  buffered pread (POSIX_FADV_RANDOM, no readahead) after dropping the page cache:
            first touch comes from the SSD, re-used pages then hit the page cache
  ssd-direct O_DIRECT pread of the 4 KiB page holding each row: every lookup comes from the SSD
Measures tokens/s, per-token time split, SSD bytes read (from /sys/block/<dev>/stat), and checks that
the generated tokens and the teacher-forced validation loss are identical across modes.
"""
import argparse, ctypes, json, math, os, subprocess, time
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--run", default=os.path.expanduser("~/p5a/runs/M1M"))
p.add_argument("--dense_run", default=os.path.expanduser("~/p5a/runs/A2"))
p.add_argument("--table_dir", default=os.path.expanduser("~/p5a/table"))
p.add_argument("--data", default=os.path.expanduser("~/small-models-data/tok"))
p.add_argument("--lib", default=os.path.expanduser("~/p5a/code/libfetch.so"))
p.add_argument("--dev", default="nvme0n1")
p.add_argument("--gen", type=int, default=200)
p.add_argument("--threads", type=int, default=16)
p.add_argument("--out", default=os.path.expanduser("~/p5a/serve_results.json"))
args = p.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
RES = {}


def save():
    json.dump(RES, open(args.out, "w"), indent=1)


def dev_read_bytes():
    return int(open(f"/sys/block/{args.dev}/stat").read().split()[2]) * 512


def drop_caches():
    subprocess.run(["sudo", "sh", "-c", "sync; echo 1 > /proc/sys/vm/drop_caches"], check=True)


def fincore(paths):
    return sum(lib.resident_bytes(p.encode()) for p in paths), sum(os.path.getsize(p) for p in paths)


# ------------------------------------------------------------------ model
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


# ------------------------------------------------------------------ table export / fetch
lib = ctypes.CDLL(args.lib)
lib.open_table.argtypes = [ctypes.c_char_p, ctypes.c_int]
lib.fetch_rows.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.fetch_rows.restype = ctypes.c_long
lib.fetch_chunks.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_void_p, ctypes.c_int]
lib.fetch_chunks.restype = ctypes.c_long
lib.resident_bytes.argtypes = [ctypes.c_char_p]
lib.resident_bytes.restype = ctypes.c_long


def export_tables(m):
    os.makedirs(args.table_dir, exist_ok=True)
    paths = {}
    for i in m.mem_layers:
        vals = m.B[i]["values"].contiguous().view(torch.int16).numpy().view(np.uint8)  # (rows, 2d)
        rowbytes = vals.shape[1]; rpp = 4096 // rowbytes; rows = vals.shape[0]
        npages = (rows + rpp - 1) // rpp
        buf = np.zeros((npages, 4096), np.uint8)
        full = rows // rpp
        buf[:full, :rpp * rowbytes] = vals[:full * rpp].reshape(full, rpp * rowbytes)
        path = os.path.join(args.table_dir, f"layer{i}.bin")
        buf.tofile(path)
        os.sync() if hasattr(os, "sync") else None
        paths[i] = (path, rowbytes, rpp, rows)
    return paths


class HostMem:
    """memfn for ram / ssd modes. Gathers unique rows on the CPU, ships them to the GPU."""
    def __init__(self, m, paths, mode):
        self.m, self.mode, self.paths = m, mode, paths
        self.fds, self.ram = {}, {}
        for i, (path, rowbytes, rpp, rows) in paths.items():
            if mode == "ram":
                self.ram[i] = m.B[i]["values"].contiguous().view(torch.int16).numpy().view(np.uint8)
            else:
                self.fds[i] = lib.open_table(path.encode(), 1 if mode == "ssd-direct" else 0)
                assert self.fds[i] >= 0
        self.rowbytes = paths[m.mem_layers[0]][1]; self.rpp = paths[m.mem_layers[0]][2]
        self.pin = torch.empty(1 << 27, dtype=torch.uint8).pin_memory()  # 128 MiB staging
        self.t_lookup = self.t_fetch = self.t_copy = 0.0; self.rows_req = self.rows_uniq = 0; self.calls = 0

    def __call__(self, i, b, idx, w):
        t0 = time.perf_counter()
        idx_c = idx.cpu().numpy().reshape(-1)  # sync: index lookup done on GPU
        t1 = time.perf_counter()
        uniq, inv = np.unique(idx_c, return_inverse=True)
        U = uniq.size
        stage = self.pin[:U * self.rowbytes].numpy()
        if self.mode == "ram":
            stage.reshape(U, self.rowbytes)[:] = self.ram[i][uniq]
        else:
            uq = np.ascontiguousarray(uniq, dtype=np.int64)
            err = lib.fetch_rows(self.fds[i], uq.ctypes.data, U, self.rowbytes, self.rpp, 1 if self.mode == "ssd-direct" else 0, stage.ctypes.data, args.threads)
            assert err == 0
        t2 = time.perf_counter()
        rows = self.pin[:U * self.rowbytes].to(dev, non_blocking=True).view(torch.bfloat16).view(U, -1)
        inv_t = torch.from_numpy(inv.reshape(idx.shape)).to(dev, non_blocking=True)
        k = self.m.k
        o = F.embedding_bag(inv_t.view(-1, k), rows, per_sample_weights=w.view(-1, k).to(torch.bfloat16), mode="sum")
        o = o.view(-1, b["H"], self.m.d).sum(1)  # same kernels as the gpu mode -> bit-identical
        self.t_lookup += t1 - t0; self.t_fetch += t2 - t1; self.rows_req += idx_c.size; self.rows_uniq += U; self.calls += 1
        return o

    def close(self):
        for fd in self.fds.values():
            lib.close_table(fd)


def gpu_memfn(m):
    vals = {i: m.B[i]["values"].to(dev) for i in m.mem_layers}

    def f(i, b, idx, w):
        H = b["H"]
        o = F.embedding_bag(idx.view(-1, m.k), vals[i], per_sample_weights=w.view(-1, m.k).to(torch.bfloat16), mode="sum")
        return o.view(-1, H, m.d).sum(1)
    return f, vals


# ------------------------------------------------------------------ main
meta = json.load(open(os.path.join(args.data, "meta.json")))
val = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")
rs = np.random.RandomState(0)
vo = rs.randint(0, len(val) - 300, 64)
val_batch = torch.from_numpy(np.stack([val[o:o + 257].astype(np.int64) for o in vo])).to(dev)
prompts = {B: torch.from_numpy(np.stack([val[o:o + 16].astype(np.int64) for o in rs.randint(0, len(val) - 300, B)])).to(dev) for B in (1, 32)}

sd, summ = load(args.run)
m = Model(sd, summ)
paths = export_tables(m)
tab_bytes = sum(os.path.getsize(p[0]) for p in paths.values())
RES["config"] = dict(run=os.path.basename(args.run), mem_layers=m.mem_layers, k=m.k, threads=args.threads, gen=args.gen,
                     table_file_bytes=tab_bytes, rowbytes=paths[m.mem_layers[0]][1], rows_per_4k_page=paths[m.mem_layers[0]][2],
                     rows_per_layer=paths[m.mem_layers[0]][3])
b0 = m.B[m.mem_layers[0]]
RES["index_bytes_per_layer"] = dict(qproj_bf16=b0["qproj"].numel() * 2, subkeys_bf16=b0["keys"].numel() * 2, subkeys_fp32=b0["keys"].numel() * 4)
RES["value_table_bytes_per_layer_bf16"] = b0["values"].numel() * 2
dense_bytes = sum(t.numel() * 2 for t in [m.tok, m.pos] + [v for b in m.B for kk, v in b.items() if kk in ("qkv", "o", "fc1", "fc2", "qproj", "n1", "n2")])
RES["non_table_model_bytes_bf16"] = dense_bytes
save()


def run_mode(mode, B, label=None):
    label = label or f"{mode}-B{B}"
    hm = None
    if mode == "gpu":
        m.memfn, vals = gpu_memfn(m)
    else:
        hm = HostMem(m, paths, mode); m.memfn = hm
    if mode == "ssd-cold":
        drop_caches()
    res0 = fincore([p[0] for p in paths.values()])[0]
    r0 = dev_read_bytes()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        toks = m.generate(prompts[B], args.gen)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    r1 = dev_read_bytes()
    res1 = fincore([p[0] for p in paths.values()])[0]
    steps = prompts[B].shape[1] + args.gen - 1
    ntok = steps * B
    r = dict(mode=mode, batch=B, steps=steps, tokens=ntok, seconds=dt, tok_s=ntok / dt, ms_per_step=1e3 * dt / steps,
             ssd_bytes=r1 - r0, ssd_bytes_per_token=(r1 - r0) / ntok, table_resident_before=res0, table_resident_after=res1)
    if hm:
        r.update(ms_gpu_wait_until_indices_per_step=1e3 * hm.t_lookup / steps, ms_fetch_per_step=1e3 * hm.t_fetch / steps,
                 rows_requested_per_token=hm.rows_req / ntok, unique_rows_per_token=hm.rows_uniq / ntok,
                 table_bytes_requested_per_token=hm.rows_uniq * hm.rowbytes / ntok)
        hm.close()
    RES.setdefault("decode", {})[label] = r
    save()
    print(label, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    m.memfn = None
    torch.cuda.empty_cache()
    return toks


def val_loss(mode):
    if mode == "gpu":
        m.memfn, _ = gpu_memfn(m)
    else:
        hm = HostMem(m, paths, mode); m.memfn = hm
    if mode == "ssd-direct":
        pass
    with torch.no_grad():
        tot = 0.0
        for j in range(0, 64, 8):
            xb = val_batch[j:j + 8]
            lg = m.forward_full(xb[:, :-1])
            tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1)).item()
    m.memfn = None
    return tot / 8


# warm-up (compile kernels / CUDA context)
run_mode("gpu", 1, "warmup")
ref = {}
for B in (1, 32):
    for mode in ("gpu", "ram", "ssd-direct", "ssd-cold"):
        t = run_mode(mode, B)
        if mode == "gpu":
            ref[B] = t
        else:
            RES["decode"][f"{mode}-B{B}"]["tokens_identical_to_gpu"] = bool(torch.equal(t, ref[B]))
            save()
# ssd-direct with fewer / more I/O threads (queue depth)
for th in (1, 4, 64):
    args.threads = th
    run_mode("ssd-direct", 1, f"ssd-direct-B1-threads{th}")
args.threads = 16
# warm page cache second pass: repeat ssd-cold without dropping (shows page-cache warmup)
hm = None
RES["val_loss_check"] = {md: val_loss(md) for md in ("gpu", "ssd-direct")}
RES["val_loss_check"]["identical"] = RES["val_loss_check"]["gpu"] == RES["val_loss_check"]["ssd-direct"]
RES["val_loss_check"]["note"] = "64 val sequences x 256 tokens, BF16 inference path (training eval used FP32 master weights + autocast)"
save()

# ------------------------------------------------------------------ chunky-MoE offload equivalent (I/O only)
# Same table bytes per layer, cut into FFN-sized "experts" (3 MiB ~ one 448x1792x2 BF16 FFN, 3.06 MiB).
# Per token per memory layer: top-1 expert (same FLOPs as the PKM layer). Random expert ids (uniform),
# O_DIRECT, 16 threads. B=32 tokens per step -> up to 32 distinct experts per layer per step.
CH = 3 << 20
moe = {}
fds = {i: lib.open_table(p[0].encode(), 1) for i, p in paths.items()}
nchunks = min(os.path.getsize(p[0]) for p in paths.values()) // CH
buf = torch.empty(32 * CH + 4096, dtype=torch.uint8).pin_memory()
addr = buf.data_ptr(); off = (-addr) % 4096
grs = np.random.RandomState(1)
for B in (1, 32):
    steps = 60 if B == 1 else 20
    r0 = dev_read_bytes(); t0 = time.perf_counter(); tot_chunks = 0
    for s in range(steps):
        for i in m.mem_layers:
            ch = np.unique(grs.randint(0, nchunks, B)).astype(np.int64)
            tot_chunks += ch.size
            assert lib.fetch_chunks(fds[i], ch.ctypes.data, ch.size, CH, addr + off, 16) == 0
    dt = time.perf_counter() - t0; r1 = dev_read_bytes()
    moe[f"B{B}"] = dict(steps=steps, io_ms_per_step=1e3 * dt / steps, ssd_bytes_per_token=(r1 - r0) / (steps * B),
                        distinct_experts_per_layer_step=tot_chunks / (steps * len(m.mem_layers)), io_GBps=(r1 - r0) / dt / 1e9,
                        io_only_tok_s=steps * B / dt)
    print("moe", B, moe[f"B{B}"], flush=True)
for fd in fds.values():
    lib.close_table(fd)
RES["chunky_moe_io_equivalent"] = moe
save()

# ------------------------------------------------------------------ dense baseline decode (same code path)
if os.path.exists(os.path.join(args.dense_run, "ckpt.pt")):
    sdd, sumd = load(args.dense_run)
    md = Model(sdd, sumd)
    for B in (1, 32):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            md.generate(prompts[B], args.gen)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        steps = prompts[B].shape[1] + args.gen - 1
        RES.setdefault("decode", {})[f"dense-A2-B{B}"] = dict(tok_s=steps * B / dt, ms_per_step=1e3 * dt / steps)
        print("dense", B, RES["decode"][f"dense-A2-B{B}"], flush=True)
    save()
print("DONE", flush=True)
