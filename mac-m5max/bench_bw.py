"""Part 12: MLX GPU memory-bandwidth + matmul microbench on Apple Silicon.

Usage: python bench_bw.py [--gib 2] [--seconds 0]   (--seconds > 0: run the read stream
for that long and print per-second GB/s; used as the GPU "hog" in the 6d cross-check)
Read  = mx.sum over a large bf16 array (1 read pass).
Copy  = y = x + 1 (1 read + 1 write).
Matmul = square fp16 / bf16 / fp32 GEMM, n = 8192.
"""
import argparse, json, time
import mlx.core as mx

ap = argparse.ArgumentParser()
ap.add_argument("--gib", type=float, default=2.0)
ap.add_argument("--seconds", type=float, default=0.0)
ap.add_argument("--iters", type=int, default=20)
a = ap.parse_args()
mx.set_memory_limit(36 << 30)
n = int(a.gib * (1 << 30) / 2)
x = mx.random.uniform(shape=(n // 4096, 4096)).astype(mx.bfloat16)  # 2-D: 1-D shapes are int32-limited
n = x.size
mx.eval(x)
nbytes = n * 2


def t(fn, iters):
    for _ in range(3):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); mx.eval(fn()); ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


if a.seconds > 0:
    # continuous read stream; report GB/s per ~1 s window
    t_end = time.perf_counter() + a.seconds
    out = []
    while time.perf_counter() < t_end:
        t0 = time.perf_counter(); k = 0
        while time.perf_counter() - t0 < 1.0:
            mx.eval(mx.sum(x)); k += 1
        out.append(k * nbytes / (time.perf_counter() - t0) / 1e9)
    print(json.dumps({"gpu_stream": 1, "gib": a.gib, "windows_GBps": [round(v, 1) for v in out],
                      "median_GBps": round(sorted(out)[len(out) // 2], 1)}))
    raise SystemExit

res = {"device": str(mx.default_device()), "mlx": mx.__version__, "array_GiB": a.gib}
med, best = t(lambda: mx.sum(x), a.iters)
res["read_GBps_median"] = round(nbytes / med / 1e9, 1); res["read_GBps_best"] = round(nbytes / best / 1e9, 1)
med, best = t(lambda: x + 1, a.iters)
res["copy_GBps_median"] = round(2 * nbytes / med / 1e9, 1); res["copy_GBps_best"] = round(2 * nbytes / best / 1e9, 1)
del x
for dt in (mx.float16, mx.bfloat16, mx.float32):
    m = 8192
    A = mx.random.normal((m, m)).astype(dt); B = mx.random.normal((m, m)).astype(dt); mx.eval(A, B)
    med, best = t(lambda: A @ B, 10)
    res[f"matmul_{dt}_TFLOPs".replace("mlx.core.", "")] = round(2 * m ** 3 / med / 1e12, 1)
# int4 quantized matvec (decode-like): 4-bit weights 16384 x 16384, batch 1
W = mx.random.normal((16384, 16384)).astype(mx.float16)
wq, s, b = mx.quantize(W, group_size=64, bits=4); del W
v = mx.random.normal((1, 16384)).astype(mx.float16); mx.eval(wq, s, b, v)
med, best = t(lambda: mx.quantized_matmul(v, wq, s, b, transpose=True, group_size=64, bits=4), 50)
qbytes = wq.nbytes + s.nbytes + b.nbytes
res["q4_matvec_effective_GBps"] = round(qbytes / med / 1e9, 1)
res["peak_mem_GB"] = round(mx.get_peak_memory() / 1e9, 2)
print(json.dumps(res))
