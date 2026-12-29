"""Part 5c cross-check: I/O-only replay of a synthetic trace matched to the Part 5a skew.

The retrained model (52 M tokens) uses its table far more narrowly than the Part 5a model (130 M tokens),
which would flatter a cache. Here row ids are drawn from a Zipf law over a random 40% subset of the
1,048,576 rows, with the exponent fitted so the top 1% / 10% of rows take ~42% / ~90% of lookups (the
Part 5a measurement: 38-47% and 87-92%, 35-42% of rows touched). Each token draws 4 heads x 32 distinct rows
per layer, two layers; tokens are independent (no co-access structure, so co-access packing is not tested).
Reads use the same C cache and O_DIRECT path as cache_bench.py; no model compute, so only SSD/cache time.
"""
import argparse, ctypes, json, os, subprocess, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--table_dir", default=os.path.expanduser("~/p5c/table"))
p.add_argument("--lib", default=os.path.expanduser("~/p5c/code/libcache.so"))
p.add_argument("--dev", default="nvme0n1")
p.add_argument("--out", default=os.path.expanduser("~/p5c/zipf_results.json"))
p.add_argument("--threads", type=int, default=16)
args = p.parse_args()
NROWS, ROWB, RPP = 1 << 20, 896, 4
NPAGES = NROWS // RPP
lib = ctypes.CDLL(args.lib)
lib.cache_new.restype = ctypes.c_void_p
lib.cache_new.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int]
lib.cache_preload.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
lib.cache_fetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
lib.cache_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.cache_reset_stats.argtypes = [ctypes.c_void_p]
lib.cache_free.argtypes = [ctypes.c_void_p]
rng = np.random.default_rng(5)
SUPPORT = int(0.40 * NROWS)


def shares(s):
    w = np.arange(1, SUPPORT + 1, dtype=np.float64) ** -s; c = np.cumsum(w) / w.sum()
    return c[int(0.01 * NROWS) - 1], c[int(0.10 * NROWS) - 1]


best = min(np.linspace(0.5, 1.6, 111), key=lambda s: (shares(s)[0] - 0.42) ** 2 + (shares(s)[1] - 0.90) ** 2)
t1, t10 = shares(best)
w = np.arange(1, SUPPORT + 1, dtype=np.float64) ** -best; w /= w.sum(); cdf = np.cumsum(w)
rank2row = rng.permutation(NROWS)[:SUPPORT]           # hot rows scattered over the table


def draw_token():
    rows = []
    for _ in range(4):  # 4 heads, 32 distinct rows each
        s = set()
        while len(s) < 32:
            s.update(rank2row[np.searchsorted(cdf, rng.random(48))].tolist())
        rows.extend(list(s)[:32])
    return np.array(rows, np.int64)


def trace(ntok):
    return [[draw_token(), draw_token()] for _ in range(ntok)]  # two memory layers


RES = dict(zipf_s=float(best), support_frac=0.40, top1pct_share=float(t1), top10pct_share=float(t10), runs={})
ident = np.arange(NROWS, dtype=np.int32)
freqpos = np.empty(NROWS, np.int32)                    # rows re-packed by (true) frequency rank
order = np.concatenate([rank2row, np.setdiff1d(np.arange(NROWS), rank2row)])
freqpos[order] = np.arange(NROWS, dtype=np.int32)
paths = [os.path.join(args.table_dir, f"orig_layer{i}.bin") for i in (2, 5)]
warm = trace(2000); test = {1: trace(600), 32: trace(32 * 40)}
stage = np.empty(4096 * 896, np.uint8)


def dev_read():
    return int(open(f"/sys/block/{args.dev}/stat").read().split()[2]) * 512


def run(label, B, frac, policy, page, pos):
    hs = []
    for pth in paths:
        nslots = int(round(frac * (NPAGES if page else NROWS)))
        h = lib.cache_new(pth.encode(), NROWS, ROWB, RPP, pos.ctypes.data, page, policy, nslots, args.threads)
        if policy == 1 and nslots:
            if page:
                pc = np.bincount(pos[rank2row] // RPP, weights=w, minlength=NPAGES); o = np.argsort(-pc)[:nslots]
            else:
                o = rank2row[:nslots]
            o = np.ascontiguousarray(o, np.int64); lib.cache_preload(h, o.ctypes.data, o.size)
        hs.append(h)
    if policy == 0 and frac > 0:
        for t in warm:
            for L in (0, 1):
                u = np.unique(t[L]); lib.cache_fetch(hs[L], u.ctypes.data, u.size, stage.ctypes.data)
    for h in hs:
        lib.cache_reset_stats(h)
    subprocess.run(["sudo", "sh", "-c", "sync; echo 1 > /proc/sys/vm/drop_caches"], check=True)
    toks = test[B]; r0 = dev_read(); t0 = time.perf_counter()
    for j in range(0, len(toks), B):
        for L in (0, 1):
            u = np.unique(np.concatenate([t[L] for t in toks[j:j + B]]))
            assert lib.cache_fetch(hs[L], u.ctypes.data, u.size, stage.ctypes.data) == 0
    dt = time.perf_counter() - t0; r1 = dev_read()
    st = np.zeros(3, np.int64)
    for h in hs:
        o = (ctypes.c_long * 3)(); lib.cache_stats(h, o); st += np.array(o[:]); lib.cache_free(h)
    n = len(toks)
    r = dict(batch=B, cache_frac=frac, policy=["lru", "pinned"][policy], page_granular=bool(page),
             layout="freq" if pos is freqpos else "orig", io_ms_per_step=1e3 * dt / (n / B), io_only_tok_s=n / dt,
             hit_rate=float(st[0] / max(1, st[0] + st[1])), ssd_bytes_per_token=(r1 - r0) / n,
             counted_ssd_bytes_per_token=float(st[2] * 4096 / n))
    RES["runs"][label] = r
    tmp = args.out + ".tmp"; json.dump(RES, open(tmp, "w"), indent=1); os.replace(tmp, args.out)
    print(label, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)


print("zipf s", best, "top1", t1, "top10", t10, flush=True)
for B in (1, 32):
    run(f"nocache-B{B}", B, 0.0, 0, 0, ident)
    for frac in (0.01, 0.05, 0.10, 0.25):
        for pol in (0, 1):
            nm = ["lru", "pinned"][pol]
            run(f"{nm}-{int(frac*100)}pct-row-B{B}", B, frac, pol, 0, ident)
            run(f"{nm}-{int(frac*100)}pct-freqpage-B{B}", B, frac, pol, 1, freqpos)
print("DONE", flush=True)
