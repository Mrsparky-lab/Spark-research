import json,re,sys,collections
d=json.load(open(sys.argv[1]));ts=d["tensor_storage"]
def tb(k):
    s=ts[k]["stored_tensors"]; return sum(v["n_bytes"] for v in s.values())
names=collections.Counter()
for k in ts:
    if k.startswith("layers.0.") and ".experts." not in k: names[k]+=1
for k in sorted(names): 
    s=ts[k]["stored_tensors"]
    print(k, tb(k), {kk.split(".")[-1]:(v["shape"],v["dtype"]) for kk,v in s.items()})
out={}
for L in range(43):
    e=[tb(f"layers.{L}.ffn.experts.{i}.w{j}") for i in (0,1,383) for j in (1,2,3) if f"layers.{L}.ffn.experts.{i}.w{j}" in ts]
    sh=[tb(f"layers.{L}.ffn.shared_experts.w{j}") for j in (1,2,3) if f"layers.{L}.ffn.shared_experts.w{j}" in ts]
    bits=None
    k=f"layers.{L}.ffn.experts.0.w1"
    if k in ts:
        tr=[v for kk,v in ts[k]["stored_tensors"].items() if kk.endswith("trellis")][0]
        bits=tr["shape"][-1]/16
    nonexp=sum(tb(k) for k in ts if k.startswith(f"layers.{L}.") and ".experts." not in k and ".shared_experts." not in k)
    out[L]={"expert_w123_bytes":e[:3] if e else None,"expert_bytes_all":[sum(e[i:i+3]) for i in (0,3,6)] if len(e)==9 else None,"bits":bits,"shared_bytes":sum(sh),"nonexpert_bytes":nonexp}
other=sum(tb(k) for k in ts if not k.startswith("layers."))
print(json.dumps(out)); print("other",other,[k for k in ts if not k.startswith("layers.")])
