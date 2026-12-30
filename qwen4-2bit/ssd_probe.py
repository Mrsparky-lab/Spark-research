#!/usr/bin/env python3
"""Part 11c: SSD bytes read per token for the lazily-read n-gram table, plus decode speed.
Cold = page cache dropped right before the request; warm = same request again (table rows cached).
Counts the server's /proc/PID/io read_bytes and the whole nvme0n1 read sectors (cross-check)."""
import argparse, json, subprocess, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--pid", type=int, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=256)
a = ap.parse_args()
PROMPTS = {
 "code": "Write a Python module that implements a small LRU cache class with get, put, resize and a decorator form, with docstrings and a few unit tests.",
 "chat": "Explain to a curious teenager how a refrigerator keeps food cold, step by step, and why the back of it feels warm.",
}
def pio():
    for l in open(f"/proc/{a.pid}/io"):
        if l.startswith("read_bytes"): return int(l.split()[1])
def disk():
    for l in open("/proc/diskstats"):
        f = l.split()
        if f[2] == "nvme0n1": return int(f[5]) * 512
def rss():
    d = {}
    for l in open(f"/proc/{a.pid}/status"):
        k = l.split(":")[0]
        if k in ("VmRSS", "RssAnon", "RssFile", "VmHWM"): d[k] = int(l.split()[1])
    return d
def drop():
    subprocess.run("sync; sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'", shell=True, check=True); time.sleep(2)
def gen(text):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": a.n, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False, "ignore_eos": True}
    r = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
gen("hello")  # warm-up (kernels, graph)
res = {}
for name, text in PROMPTS.items():
    for mode in ("cold", "warm"):
        if mode == "cold": drop()
        p0, d0 = pio(), disk(); t0 = time.time()
        out = gen(text)
        p1, d1 = pio(), disk()
        tm = out.get("timings", {})
        ntok = tm.get("prompt_n", 0) + tm.get("predicted_n", 0)
        res[f"{name}_{mode}"] = {"prompt_n": tm.get("prompt_n"), "gen_n": tm.get("predicted_n"),
            "decode_tok_s": round(tm.get("predicted_per_second", 0), 1), "prefill_tok_s": round(tm.get("prompt_per_second", 0), 1),
            "proc_read_bytes": p1 - p0, "disk_read_bytes": d1 - d0,
            "proc_bytes_per_tok": round((p1 - p0) / max(ntok, 1)), "disk_bytes_per_tok": round((d1 - d0) / max(ntok, 1)),
            "wall_s": round(time.time() - t0, 2), "rss_after_kb": rss()}
        print(name, mode, json.dumps(res[f"{name}_{mode}"]), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
c = res["code_cold"]; w = res["code_warm"]
print(f"code cold {c['decode_tok_s']} tok/s {c['proc_bytes_per_tok']} B/tok (disk {c['disk_bytes_per_tok']}) | warm {w['decode_tok_s']} tok/s {w['proc_bytes_per_tok']} B/tok")
