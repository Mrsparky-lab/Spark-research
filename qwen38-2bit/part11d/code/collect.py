#!/usr/bin/env python3
"""Part 11d: one row per run from ~/p11d/res/*: speed medians, peak RAM drop, HumanEval, GPU temp max, acceptance."""
import json, os, glob, sys
root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/p11d/res")
rows = {}
for d in sorted(glob.glob(root + "/*/")):
    name = os.path.basename(d.rstrip("/"))
    r = {}
    try:
        s = json.load(open(d + "speed.json"))
        r["code_tps"] = round(s.get("decode_code_median") or 0, 1)
        r["chat_tps"] = round(s.get("decode_chat_median") or 0, 1)
        r["prefill_tps"] = round(s.get("prefill_median_tps") or 0)
        r["prefill_prompt_tokens"] = [x.get("prompt_tokens") for x in s.get("prefill", [])]
    except Exception:
        pass
    try:
        before = int(open(d + "mem_before_kb").read().split()[0])
        av = []
        for l in open(d + "mem.log"):
            p = l.split()
            if len(p) >= 2 and p[1].isdigit():
                av.append(int(p[1]))
            if len(p) >= 3:
                t = p[2].split(",")[0]
                if t.replace(".", "").isdigit():
                    r["gpu_temp_max"] = max(r.get("gpu_temp_max", 0), float(t))
        if av:
            r["peak_ram_gb"] = round((before - min(av)) / 1048576 * 1.073741824, 1)   # GB (1e9)
            r["min_memavail_gb"] = round(min(av) / 1048576 * 1.073741824, 1)
    except Exception:
        pass
    try:
        h = json.load(open(d + "he/summary.json"))
        r["humaneval"] = f"{h['passed']}/{h['n']}"
    except Exception:
        pass
    rows[name] = r
    print(name, json.dumps(r))
json.dump(rows, open(root + "/summary.json", "w"), indent=1)
