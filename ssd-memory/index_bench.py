"""Part 5a tiering test: cost of the index lookup (query projection + product-key top-k) per token,
on the CPU (index resident in CPU caches vs evicted to DRAM) and on the GPU, versus fetching the
selected value rows from the SSD (O_DIRECT) or RAM.
"""
import argparse, ctypes, json, os, time
import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--run", default=os.path.expanduser("~/p5a/runs/M1M"))
p.add_argument("--table_dir", default=os.path.expanduser("~/p5a/table"))
p.add_argument("--lib", default=os.path.expanduser("~/p5a/code/libfetch.so"))
p.add_argument("--out", default=os.path.expanduser("~/p5a/index_results.json"))
p.add_argument("--cpus", default="0", help="taskset-style single core for the CPU test is set outside")
args = p.parse_args()
sd = torch.load(os.path.join(args.run, "ckpt.pt"), map_location="cpu")
summ = json.load(open(os.path.join(args.run, "summary.json")))
k = summ["mem_k"]; layer = summ["mem_layers"][0]; pre = f"blocks.{layer}.pkm."
Wq = sd[pre + "qproj.weight"].float().contiguous()
keys = sd[pre + "keys"].float().contiguous()
H, _, ns, h2 = keys.shape
R = {"layer": layer, "H": H, "n_sub": ns, "half_dim": h2, "k": k,
     "index_bytes_fp32": (Wq.numel() + keys.numel()) * 4, "index_bytes_bf16": (Wq.numel() + keys.numel()) * 2}


def lookup(x, Wq, keys):
    N = x.shape[0]
    q = F.rms_norm((x @ Wq.t()).view(N, H, 2, h2), (h2,), None, 1e-6)
    s = torch.einsum("nhpd,hpkd->nhpk", q, keys)
    s1, i1 = s[:, :, 0].topk(k, -1); s2, i2 = s[:, :, 1].topk(k, -1)
    sc, ij = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).view(N, H, k * k).topk(k, -1)
    return i1.gather(-1, ij // k) * ns + i2.gather(-1, ij % k), F.softmax(sc, -1)


flush = np.ones(256 << 20, np.uint8)  # 256 MiB, larger than all CPU caches
x = torch.randn(1, Wq.shape[1])
for th in (1, 4):
    torch.set_num_threads(th)
    for dt in ("fp32", "bf16"):
        W_, K_ = (Wq, keys) if dt == "fp32" else (Wq.bfloat16(), keys.bfloat16())
        xx = x if dt == "fp32" else x.bfloat16()
        for _ in range(50):
            lookup(xx, W_, K_)
        n = 300
        t0 = time.perf_counter()
        for _ in range(n):
            lookup(xx, W_, K_)
        warm = (time.perf_counter() - t0) / n
        tot = 0.0
        for _ in range(60):
            flush += 1  # evict caches (touches 256 MiB)
            t0 = time.perf_counter(); lookup(xx, W_, K_); tot += time.perf_counter() - t0
        cold = tot / 60
        R[f"cpu_{dt}_threads{th}_us_warm_cache"] = warm * 1e6
        R[f"cpu_{dt}_threads{th}_us_after_cache_flush"] = cold * 1e6
        print(th, dt, round(warm * 1e6, 1), round(cold * 1e6, 1), flush=True)
torch.set_num_threads(4)

# GPU lookup (per call; one memory layer), batch 1 and 32 tokens
Wg, Kg = Wq.cuda().bfloat16(), keys.cuda()
for B in (1, 32):
    xg = torch.randn(B, Wq.shape[1], device="cuda", dtype=torch.bfloat16)
    def gl():
        q = F.rms_norm(F.linear(xg, Wg).float().view(B, H, 2, h2), (h2,), None, 1e-6)
        s = torch.einsum("nhpd,hpkd->nhpk", q, Kg)
        s1, i1 = s[:, :, 0].topk(k, -1); s2, i2 = s[:, :, 1].topk(k, -1)
        sc, ij = (s1.unsqueeze(-1) + s2.unsqueeze(-2)).view(B, H, k * k).topk(k, -1)
        return i1.gather(-1, ij // k) * ns + i2.gather(-1, ij % k)
    for _ in range(50):
        gl()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(500):
        gl()
    e1.record(); torch.cuda.synchronize()
    R[f"gpu_B{B}_us_per_lookup"] = e0.elapsed_time(e1) * 1e3 / 500
    t0 = time.perf_counter()
    for _ in range(200):
        gl().cpu()
    R[f"gpu_B{B}_us_per_lookup_incl_sync_copy"] = (time.perf_counter() - t0) * 1e6 / 200
    print("gpu", B, R[f"gpu_B{B}_us_per_lookup"], R[f"gpu_B{B}_us_per_lookup_incl_sync_copy"], flush=True)

# SSD (O_DIRECT) and RAM row fetch for one token's selected rows, one layer, real lookups
lib = ctypes.CDLL(args.lib)
lib.open_table.argtypes = [ctypes.c_char_p, ctypes.c_int]
lib.fetch_rows.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.fetch_rows.restype = ctypes.c_long
path = os.path.join(args.table_dir, f"layer{layer}.bin")
fd = lib.open_table(path.encode(), 1)
rowbytes = Wq.shape[1] * 2; rpp = 4096 // rowbytes
xs = torch.randn(400, Wq.shape[1])
torch.set_num_threads(4)
ids = [np.unique(lookup(xs[j:j + 1], Wq, keys)[0].numpy().ravel()).astype(np.int64) for j in range(400)]
R["unique_rows_per_token_per_layer"] = float(np.mean([a.size for a in ids]))
out = np.empty(4096 * 256, np.uint8)
vals = sd[pre + "values"].view(torch.int16).numpy().view(np.uint8)
for th in (1, 4, 16, 64):
    t0 = time.perf_counter()
    for a in ids[:200]:
        lib.fetch_rows(fd, a.ctypes.data, a.size, rowbytes, rpp, 1, out.ctypes.data, th)
    R[f"ssd_direct_threads{th}_us_per_token_layer"] = (time.perf_counter() - t0) * 1e6 / 200
    print("ssd", th, R[f"ssd_direct_threads{th}_us_per_token_layer"], flush=True)
t0 = time.perf_counter()
for a in ids[:200]:
    vals[a]
R["ram_gather_us_per_token_layer"] = (time.perf_counter() - t0) * 1e6 / 200
os.close(fd)
json.dump(R, open(args.out, "w"), indent=1)
print(json.dumps(R, indent=1))
