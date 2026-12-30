#!/usr/bin/env python3
"""Part 11c: summarise a server run. mem.log columns: t VmHWM VmRSS RssAnon RssFile RssShmem proc_read_bytes MemAvailable
nvme_read_bytes [gpu_MiB]. Peak need = max over samples of (RssAnon + RssFile + GPU MiB): host memory the process
holds (incl. mapped table pages in cache) plus its GPU allocation (on GB10 both come from the same 128 GB)."""
import json, sys
R = sys.argv[1]
rows = []
for l in open(f"{R}/mem.log"):
    f = l.split()
    if len(f) >= 9:
        rows.append([float(x) for x in f[:9]] + [float(f[9]) if len(f) > 9 else 0.0])
G = 1024 * 1024
base = int(open(f"{R}/mem_base_kb").read().split()[0])
out = {"peak_rss_gib": round(max(r[2] for r in rows) / G, 2),
       "peak_anon_gib": round(max(r[3] for r in rows) / G, 2),
       "peak_file_gib": round(max(r[4] for r in rows) / G, 2),
       "peak_gpu_gib": round(max(r[9] for r in rows) / 1024, 2),
       "peak_rss_plus_gpu_gib": round(max(r[2] / G + r[9] / 1024 for r in rows), 2),
       "steady_rss_plus_gpu_gib": round(sorted(r[2] / G + r[9] / 1024 for r in rows[len(rows) // 2:])[-1], 2),
       "final_file_rss_gib": round(rows[-1][4] / G, 2),
       "max_memavail_drop_gib": round((base - min(r[7] for r in rows)) / G, 2),
       "server_read_bytes_total_gb": round((rows[-1][6] - rows[0][6]) / 1e9, 2)}
print(json.dumps(out))
