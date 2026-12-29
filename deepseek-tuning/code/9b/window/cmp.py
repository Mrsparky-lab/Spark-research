#!/usr/bin/env python3
"""cmp.py ref.jsonl new.jsonl: identical greedy texts by id (exactness gate)."""
import json, sys
a = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1]) if l.strip()}
b = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[2]) if l.strip()}
same = [k for k in a if k in b and "text" in a[k] and a[k].get("text") == b[k].get("text")]
diff = [k for k in a if k not in same]
first = {}
for k in diff:
    x, y = a[k].get("text", ""), b.get(k, {}).get("text", "")
    i = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    first[k] = i
print(json.dumps({"identical": len(same), "of": len(a), "differ": diff, "first_diff_char": first}))
