#!/usr/bin/env python3
"""Parts 11/13: HumanEval pass@1 (greedy) against an OpenAI-compatible endpoint (local llama-server or a hosted API).
Generates completions, then executes tests inside a network-less systemd sandbox.
usage: humaneval_run.py --base URL --model NAME --out DIR [--n 164] [--key-file F] [--provider P] [--max-price X]
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request
import concurrent.futures as cf

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--data", default="humaneval.jsonl")
ap.add_argument("--n", type=int, default=164)
ap.add_argument("--par", type=int, default=1)
ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--key-file", default=None)
ap.add_argument("--provider", default=None)
ap.add_argument("--max-price", type=float, default=None)
ap.add_argument("--no-gen", action="store_true")
ap.add_argument("--cap-usd", type=float, default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
probs = [json.loads(l) for l in open(a.data)][: a.n]
key = open(os.path.expanduser(a.key_file)).read().strip() if a.key_file else None

SYS = "You are a careful Python programmer."
def user_msg(p):
    return ("Complete the following Python function. Reply with the complete function "
            "(including the signature and any needed imports) in a single ```python code block, no explanation.\n\n"
            + p["prompt"])

import threading
_spent = [0.0]; _lock = threading.Lock()
def gen(p):
    with _lock:
        if a.cap_usd is not None and _spent[0] >= a.cap_usd:
            return {"error": "CAP_REACHED %.4f" % _spent[0]}
    body = {"model": a.model, "temperature": 0, "max_tokens": a.max_tokens,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user_msg(p)}]}
    if key is None:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["cache_prompt"] = False
    else:
        body["reasoning"] = {"effort": "minimal"}  # hosted Ergo: reasoning cannot be switched off; minimal = closest to local thinking-off
        if a.provider:
            body["provider"] = {"order": [a.provider], "allow_fallbacks": False,
                                **({"max_price": {"prompt": a.max_price, "completion": a.max_price}} if a.max_price else {})}
        body["usage"] = {"include": True}
    hdr = {"Content-Type": "application/json"}
    if key: hdr["Authorization"] = "Bearer " + key
    for t in range(4):
        try:
            req = urllib.request.Request(a.base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=hdr)
            t0 = time.time()
            r = json.load(urllib.request.urlopen(req, timeout=600))
            r["_wall"] = time.time() - t0
            c = (r.get("usage") or {}).get("cost") or 0
            with _lock:
                _spent[0] += float(c)
                open(os.path.join(a.out, "cost.log"), "a").write("%s %.6f total %.6f provider=%s\n" % (p["task_id"], float(c), _spent[0], r.get("provider")))
            return r
        except Exception as e:
            err = str(e); time.sleep(5 * (t + 1))
    return {"error": err}

def extract(p, text):
    m = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
    code = max(m, key=len) if m else text
    if ("def " + p["entry_point"]) not in code:
        code = p["prompt"] + code  # body-only answer
    # keep imports from the prompt header
    hdr = "\n".join(l for l in p["prompt"].splitlines() if l.startswith(("import ", "from ")))
    return hdr + "\n" + code

gen_path = os.path.join(a.out, "generations.jsonl")
if not a.no_gen:
    done = {}
    if os.path.exists(gen_path):
        for l in open(gen_path):
            d = json.loads(l); done[d["task_id"]] = d
    todo = [p for p in probs if p["task_id"] not in done]
    with open(gen_path, "a") as fh, cf.ThreadPoolExecutor(a.par) as ex:
        for p, r in zip(todo, ex.map(gen, todo)):
            rec = {"task_id": p["task_id"], "resp": r}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            done[p["task_id"]] = rec
            print(p["task_id"], "ok" if "choices" in r else r.get("error", "?")[:80], flush=True)

# build test programs
gens = {}
for l in open(gen_path):
    d = json.loads(l); gens[d["task_id"]] = d
sbx = "/tmp/he-sandbox-" + os.path.basename(a.out.rstrip("/"))
os.makedirs(sbx, exist_ok=True)
manifest = []
tok_out = 0; tps = []
for i, p in enumerate(probs):
    r = gens.get(p["task_id"], {}).get("resp", {})
    text = r["choices"][0]["message"].get("content") or "" if "choices" in r else ""
    u = r.get("usage", {}); tok_out += u.get("completion_tokens", 0)
    tm = r.get("timings", {})
    if tm.get("predicted_per_second") and tm.get("predicted_n", 0) >= 64: tps.append(tm["predicted_per_second"])
    prog = extract(p, text) + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n"
    fn = f"t{i:03d}.py"; open(os.path.join(sbx, fn), "w").write(prog)
    manifest.append(fn)
harness = os.path.join(sbx, "harness.py")
open(harness, "w").write('''import subprocess, json, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
res = {}
for fn in sys.argv[1:]:
    try:
        r = subprocess.run([sys.executable, "-I", fn], capture_output=True, timeout=15)
        res[fn] = r.returncode == 0
    except subprocess.TimeoutExpired:
        res[fn] = False
print(json.dumps(res))
''')
cmd = ["sudo", "-n", "systemd-run", "--wait", "--pipe", "-q", "-p", "PrivateNetwork=yes", "-p", "User=" + os.environ.get("USER", "nobody"),
       "-p", "ProtectHome=tmpfs", "-p", f"BindReadOnlyPaths={sbx}", "-p", "ProtectSystem=strict", "-p", "NoNewPrivileges=yes",
       "-p", "MemoryMax=4G", "-p", "RuntimeMaxSec=1800", "-p", "PrivateTmp=no", "/usr/bin/python3", "-I", harness] + manifest
out = subprocess.run(cmd, capture_output=True, text=True)
res = json.loads(out.stdout.strip().splitlines()[-1])
passed = sum(res.values())
summary = {"model": a.model, "n": len(probs), "passed": passed, "pass@1": passed / len(probs),
           "completion_tokens": tok_out, "median_decode_tps": sorted(tps)[len(tps) // 2] if tps else None,
           "per_task": {probs[i]["task_id"]: res[f"t{i:03d}.py"] for i in range(len(probs))}}
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}))
