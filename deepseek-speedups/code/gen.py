"""Part 8a-prep corpus: target-model answers to public prompts via a paid hosted API.

- Prompts: MBPP (all splits), HumanEval, CodeAlpaca-20k (code); UltraChat-200k test_gen first turns (chat).
- Greedy (temperature 0), reasoning disabled, max_tokens cap.
- Every call's billed cost is appended to costs.jsonl; the run stops before the spend cap.
- API key is read from a file into the Authorization header only; never printed or logged.
usage: python -I gen.py --dl DIR --out DIR --model ID [--cap 3.0] [--max_out_tokens 5e6] [--workers 32] [--test 1]
"""
import argparse, json, os, random, threading, time, queue
import pyarrow.parquet as pq
import requests

p = argparse.ArgumentParser()
p.add_argument("--dl", required=True)
p.add_argument("--out", required=True)
p.add_argument("--model", required=True)
p.add_argument("--keyfile", required=True)
p.add_argument("--endpoint", required=True)
p.add_argument("--cap", type=float, default=3.0)
p.add_argument("--max_out_tokens", type=float, default=5e6)
p.add_argument("--max_tokens", type=int, default=1536)
p.add_argument("--workers", type=int, default=32)
p.add_argument("--n_alpaca", type=int, default=8000)
p.add_argument("--n_chat", type=int, default=7000)
p.add_argument("--max_minutes", type=float, default=60)
p.add_argument("--test", type=int, default=0)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
KEY = open(os.path.expanduser(a.keyfile)).read().strip()


def prompts():
    P = []
    for split in ["train", "test", "validation", "prompt"]:
        t = pq.read_table(f"{a.dl}/mbpp/full/{split}-00000-of-00001.parquet").to_pylist()
        for r in t:
            P.append(("code", "mbpp", f"mbpp-{r['task_id']}", f"{r['text']}\nYour code should pass these tests:\n" + "\n".join(r["test_list"]) + "\nWrite the Python function."))
    for r in pq.read_table(f"{a.dl}/he/openai_humaneval/test-00000-of-00001.parquet").to_pylist():
        P.append(("code", "humaneval", r["task_id"].replace("/", "-"), "Complete the following Python function. Return the full function.\n\n" + r["prompt"]))
    ca = json.load(open(f"{a.dl}/ca/code_alpaca_20k.json"))
    rng = random.Random(8)
    rng.shuffle(ca)
    for i, r in enumerate(ca[: a.n_alpaca]):
        txt = r["instruction"] + (("\n\nInput:\n" + r["input"]) if r.get("input") else "")
        P.append(("code", "codealpaca", f"ca-{i}", txt))
    uc = pq.read_table(f"{a.dl}/uc/data/test_gen-00000-of-00001-3d4cd8309148a71f.parquet", columns=["prompt_id", "prompt"]).to_pylist()
    rng.shuffle(uc)
    for r in uc[: a.n_chat]:
        if r["prompt"] and len(r["prompt"]) < 6000:
            P.append(("chat", "ultrachat", f"uc-{r['prompt_id'][:16]}", r["prompt"]))
    rng.shuffle(P)
    return P


P = prompts()
done = set()
cp = os.path.join(a.out, "corpus.jsonl")
if os.path.exists(cp):
    for l in open(cp):
        done.add(json.loads(l)["id"])
spent = 0.0
out_tok = 0
costp = os.path.join(a.out, "costs.jsonl")
if os.path.exists(costp):
    for l in open(costp):
        c = json.loads(l)
        spent += c.get("cost") or 0.0
        out_tok += c.get("completion_tokens") or 0
print(f"prompts {len(P)} already done {len(done)} spent {spent:.4f} out_tok {out_tok}", flush=True)
lock = threading.Lock()
stop = threading.Event()
t0 = time.time()
q = queue.Queue()
for x in P:
    if x[2] not in done:
        q.put(x)
if a.test:
    q = queue.Queue()
    for x in [y for y in P if y[0] == "code"][:1] + [y for y in P if y[0] == "chat"][:1]:
        q.put(x)
fc = open(cp, "a")
fk = open(costp, "a")
stats = {"ok": 0, "err": 0}


def call(item):
    dom, src, pid, text = item
    body = {"model": a.model, "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": a.max_tokens,
            "reasoning": {"enabled": False}, "usage": {"include": True}, "provider": {"sort": "throughput"}}
    for attempt in range(4):
        try:
            r = requests.post(a.endpoint, headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}, json=body, timeout=(15, 120))
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            return {"error_status": r.status_code, "error_text": r.text[:300]}
        except Exception as e:  # network
            time.sleep(5 * (attempt + 1))
            last = str(e)[:200]
    return {"error_status": -1}


def worker():
    global spent, out_tok
    while not stop.is_set():
        try:
            item = q.get_nowait()
        except queue.Empty:
            return
        with lock:
            if spent >= a.cap - 0.05 or out_tok >= a.max_out_tokens or (time.time() - t0) / 60 > a.max_minutes:
                stop.set()
                return
        j = call(item)
        if "choices" not in j:
            with lock:
                stats["err"] += 1
                fk.write(json.dumps({"t": time.time(), "id": item[2], "error": j.get("error_status"), "cost": 0.0}) + "\n"); fk.flush()
            continue
        u = j.get("usage", {}) or {}
        msg = j["choices"][0].get("message", {})
        rec_c = {"t": round(time.time(), 1), "id": item[2], "cost": u.get("cost"), "prompt_tokens": u.get("prompt_tokens"),
                 "completion_tokens": u.get("completion_tokens"),
                 "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "provider": j.get("provider")}
        rec = {"id": item[2], "domain": item[0], "src": item[1], "prompt": item[3], "response": msg.get("content") or "",
               "has_reasoning": bool(msg.get("reasoning")), "finish": j["choices"][0].get("finish_reason"), "provider": j.get("provider"),
               "model": j.get("model")}
        with lock:
            spent += u.get("cost") or 0.0
            out_tok += u.get("completion_tokens") or 0
            stats["ok"] += 1
            fk.write(json.dumps(rec_c) + "\n"); fk.flush()
            fc.write(json.dumps(rec) + "\n"); fc.flush()
            if a.test:
                print(json.dumps(rec_c), "| model", rec["model"], "| finish", rec["finish"], "| reasoning", rec["has_reasoning"], "| resp:", rec["response"][:200].replace("\n", "\\n"), flush=True)


def reporter():
    while not stop.is_set() and any(t.is_alive() for t in ths):
        with lock:
            s = {"ok": stats["ok"], "err": stats["err"], "spent_usd": round(spent, 4), "out_tok": out_tok, "left": q.qsize(), "min": round((time.time() - t0) / 60, 1)}
        json.dump(s, open(os.path.join(a.out, "gen_status.json.tmp"), "w")); os.replace(os.path.join(a.out, "gen_status.json.tmp"), os.path.join(a.out, "gen_status.json"))
        print(json.dumps(s), flush=True)
        time.sleep(30)


ths = [threading.Thread(target=worker, daemon=True) for _ in range(1 if a.test else a.workers)]
for t in ths:
    t.start()
rt = threading.Thread(target=reporter, daemon=True); rt.start()
for t in ths:
    t.join()
stop.set()
s = {"ok": stats["ok"], "err": stats["err"], "spent_usd": round(spent, 4), "out_tok": out_tok, "left": q.qsize(), "min": round((time.time() - t0) / 60, 1), "state": "done"}
json.dump(s, open(os.path.join(a.out, "gen_status.json"), "w"))
print("FINAL", json.dumps(s), flush=True)
