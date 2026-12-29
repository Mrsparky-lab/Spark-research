#!/usr/bin/env python3
"""Recompute the headline numbers in README.md from the raw files in data/.

Usage:  python3 -I tools/summarise.py [path/to/data]

Standard library only. Prints plain-text tables; nothing is written to disk.
"""
import glob
import json
import os
import re
import statistics as st
import sys

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data")
NODES = ("node-a", "node-b")


def jl(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line.startswith("{"):
            out.append(json.loads(line))
    return out


def p(*a):
    print(*a)


def section(t):
    p("\n== " + t)


def have(*parts):
    return os.path.exists(os.path.join(DATA, *parts))


# ---------------------------------------------------------------- tensor cores
section("Tensor-core mma.sync throughput (node-b; TFLOPS dense; max over 8 and 16 warps/SM)")
rows = jl(os.path.join(DATA, "node-b", "mma-throughput.jsonl"))
kinds = {}
for r in rows:
    if r["blocks"] >= 96:  # 2 or 4 blocks x 4 warps per SM
        kinds.setdefault(r["kind"], []).append(r["TFLOPS"])
for k, v in kinds.items():
    p(f"  {k:45s} {max(v):7.1f}")
p("  (4 warps/SM, for reference:)")
for r in rows:
    if r["blocks"] == 48:
        p(f"    {r['kind']:43s} {r['TFLOPS']:7.1f}")
lat = jl(os.path.join(DATA, "node-b", "mma-latency.jsonl"))
v = [r["ns_per_mma_per_warp"] for r in lat]
p(f"  single dependent chain latency: {min(v):.1f}-{max(v):.1f} ns per mma (all kinds)")

# ---------------------------------------------------------------- memory bandwidth
section("GPU memory bandwidth (GB/s), DRAM-sized footprints 64 MiB - 16 GiB")
for n in NODES:
    rows = jl(os.path.join(DATA, n, "membw.jsonl"))
    by = {}
    for r in rows:
        if r.get("test", "").startswith("gpu_") and r.get("MiB", 0) >= 64 and "pageable" not in r["test"] and "pinned" not in r["test"]:
            by.setdefault(r["test"], []).append(r["GBps"])
    s = "  ".join(f"{k[4:]} {min(v):.0f}-{max(v):.0f}" for k, v in by.items())
    p(f"  {n}: {s}")
    extra = {r["test"]: r["GBps"] for r in rows if r.get("MiB") == 1024 and ("H2D" in r.get("test", "") or "D2H" in r.get("test", "") or "host" in r.get("test", "") or "ATS" in r.get("test", ""))}
    p(f"        1 GiB host<->device: " + ", ".join(f"{k} {v:.0f}" for k, v in extra.items()))
    dev = rows[0]
    p(f"        device: {dev['dev']} cc {dev['cc']} SMs {dev['sm']} L2 {dev['l2_bytes']} B smem_optin {dev['smem_optin']} B")

# ---------------------------------------------------------------- GPU latency
section("GPU pointer-chase latency (ns), 128 B stride")
for n in NODES:
    rows = jl(os.path.join(DATA, n, "gpu-latency.jsonl"))
    s = ", ".join(f"{r['footprint_KiB']//1024 if r['footprint_KiB']>=1024 else r['footprint_KiB']}{'MiB' if r['footprint_KiB']>=1024 else 'KiB'}:{r['ns']:.0f}"
                  for r in rows if r["mem"] == "cudaMalloc" and r["stride"] == 128)
    p(f"  {n} cudaMalloc: {s}")
    s = ", ".join(f"{r['mem']} {r['footprint_KiB']//1024}MiB s{r['stride']}:{r['ns']:.0f}" for r in rows if r["mem"] != "cudaMalloc" and r["stride"] == 128)
    p(f"  {n} other:      {s}")

# ---------------------------------------------------------------- CPU
section("CPU STREAM (GB/s) and single-thread pointer chase (ns)")
for n in NODES:
    for r in jl(os.path.join(DATA, n, "cpu-stream.jsonl")):
        if r["test"] == "cpu_stream":
            p(f"  {n} threads={r['threads']:2d} cpus={r['cpus'][:40]:40s} copy {r['copy_GBps']:.0f} triad {r['triad_GBps']:.0f}")
        else:
            p(f"  {n}   chase {r['KiB']:>8} KiB: {r['ns']:.1f} ns")

# ---------------------------------------------------------------- launch
section("Kernel launch cost (us per kernel, chain of 1000)")
for n in NODES:
    rows = jl(os.path.join(DATA, n, "launch.jsonl"))
    for r in rows:
        if r["n"] == 1000:
            p(f"  {n} {r['kernel']:18s} {r['mode']:10s} {r['us_per_kernel']:.2f}")

# ---------------------------------------------------------------- RoCE
section("RoCE perftest (node-b client -> node-a server)")
for f in sorted(glob.glob(os.path.join(DATA, "node-b", "roce", "*lat*.txt"))):
    vals = {}
    for line in open(f):
        m = re.match(r"\s*(\d+)\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            vals[int(m.group(1))] = float(m.group(4))  # t_typical
    sel = [2, 256, 4096, 16384, 65536, 1048576]
    p(f"  {os.path.basename(f):28s} t_typical us: " + ", ".join(f"{s}B {vals[s]:.2f}" for s in sel if s in vals))
for f in sorted(glob.glob(os.path.join(DATA, "node-b", "roce", "*bw*.txt"))):
    last = None
    for line in open(f):
        m = re.match(r"\s*(\d+)\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            last = (int(m.group(1)), float(m.group(3)))
            if "small" in f and last[0] in (4096, 8192, 65536):
                p(f"  {os.path.basename(f):28s} {last[0]} B: {last[1]:.1f} Gb/s avg")
    if "small" not in f:
        p(f"  {os.path.basename(f):28s} {last[0]} B: {last[1]:.2f} Gb/s avg")

section("NCCL 2-rank (us, eager / graph)")
for r in jl(os.path.join(DATA, "node-b", "nccl-rank0.jsonl")):
    p(f"  {r['test']:15s} {r['bytes_per_rank']:>9} B/rank  {r['us_eager']:7.1f} / {r['us_graph']:7.1f}   algbw {r['busbw_GBps_eager']:.2f} GB/s")

# ---------------------------------------------------------------- NVMe
section("NVMe 4 KiB random read after idle gaps (clat, us)")
for n in NODES:
    for state in ("on", "off"):
        out = []
        for gap in (30, 200, 500, 1000, 3000, 5000):
            j = json.load(open(os.path.join(DATA, n, "nvme", f"apst-{state}-gap{gap}.json")))["jobs"][0]["read"]["clat_ns"]
            out.append(f"{gap}ms p50 {j['percentile']['50.000000']/1e3:.0f} max {j['max']/1e3:.0f}")
        idle = [json.load(open(os.path.join(DATA, n, "nvme", f"apst-{state}-idle30-{i}.json")))["jobs"][0]["read"]["clat_ns"]["max"] / 1e3 for i in (1, 2, 3)]
        p(f"  {n} APST {state:3s}: " + " | ".join(out) + f" | 30s idle: {', '.join(f'{x:.0f}' for x in idle)}")
    for state in ("on", "off"):
        s = []
        for t in ("qd1-4k", "qd32-4k", "qd32-16k"):
            j = json.load(open(os.path.join(DATA, n, "nvme", f"apst-{state}-{t}.json")))["jobs"][0]["read"]
            s.append(f"{t} {j['iops']:.0f} IOPS mean {j['clat_ns']['mean']/1e3:.0f} us")
        p(f"  {n} APST {state:3s} steady: " + ", ".join(s))

# ---------------------------------------------------------------- soak
section("10-minute FP8 tensor soak")
for n in NODES:
    tf = jl(os.path.join(DATA, n, "soak-tflops.jsonl"))
    T = max(r["t"] for r in tf)
    first = st.mean(r["TFLOPS"] for r in tf if r["t"] < 60)
    last = st.mean(r["TFLOPS"] for r in tf if r["t"] >= T - 60)
    rows = [l.strip().split(", ") for l in open(os.path.join(DATA, n, "soak-smi.csv"))]
    busy = [r for r in rows if r[-1].strip() != "0 %"]
    clk = [int(r[1].split()[0]) for r in busy]
    pw = [float(r[2].split()[0]) for r in busy]
    tmp = [int(r[3]) for r in busy]
    reasons = sorted(set(r[4] for r in busy))
    th = [l.split() for l in open(os.path.join(DATA, n, "soak-thermal.txt"))]
    hot = max(int(x[1]) for x in th) / 1000
    cnt = []
    for f in ("soak-perf-before.txt", "soak-perf-after.txt"):
        m = re.search(r"SW Power Capping\s*:\s*(\d+) us", open(os.path.join(DATA, n, f)).read())
        cnt.append(int(m.group(1)))
    p(f"  {n}: {T}s, TFLOPS first min {first:.1f} last min {last:.1f} ({(last/first-1)*100:+.1f}%), "
      f"SM clock mean {st.mean(clk):.0f} MHz (min {min(clk)}), GPU power mean {st.mean(pw):.1f} W, "
      f"GPU temp {min(tmp)}->{max(tmp)} C, hottest thermal zone {hot:.1f} C, active reasons {reasons}, "
      f"SW power cap counter +{(cnt[1]-cnt[0])/1e6:.3f} s during soak")
if have("node-b", "combo-cpu+gpu-tflops.jsonl"):
    tf = jl(os.path.join(DATA, "node-b", "combo-cpu+gpu-tflops.jsonl"))
    rows = [l.strip().split(", ") for l in open(os.path.join(DATA, "node-b", "combo-cpu+gpu-smi.csv"))]
    b = [r for r in rows if int(r[1].split()[0]) > 500]
    p(f"  node-b CPU STREAM + GPU FP8 ({max(r['t'] for r in tf)}s): mean {st.mean(r['TFLOPS'] for r in tf):.1f} TFLOPS, "
      f"SM clock {st.mean(int(r[1].split()[0]) for r in b):.0f} MHz, max GPU temp {max(int(r[3]) for r in b)} C, reasons {sorted(set(r[4] for r in b))}")
