#!/usr/bin/env python3
"""p9b load client (runs on the head Spark; engine API on 127.0.0.1:8888).
usage: python3 -I p58load.py --in prompts.jsonl --out out.jsonl [--par 1] [--max-tokens 256] [--deadline-s 0]
       [--predict-from prev.jsonl]   (send each id's previous answer as OpenAI `prediction`)
prompts.jsonl: {"id","prompt"} per line. Greedy (temperature 0, top_p 1, seed 1), thinking off.
Stops starting new requests after --deadline-s seconds, or when ~/p9b/STOP_LOAD exists (guard)."""
import argparse, json, os, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

p = argparse.ArgumentParser()
p.add_argument("--in", dest="inp", required=True)
p.add_argument("--out", required=True)
p.add_argument("--par", type=int, default=1)
p.add_argument("--max-tokens", type=int, default=256)
p.add_argument("--deadline-s", type=float, default=0)
p.add_argument("--predict-from", default=None)
p.add_argument("--thinking-mode", default="kwargs", choices=["kwargs", "anthropic", "effort", "none"])
a = p.parse_args()
K = open(os.path.expanduser("$ENGINE_HOME/api-key")).read().strip()
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
rows = [json.loads(l) for l in open(a.inp) if l.strip()]
prev = {}
if a.predict_from:
    for l in open(a.predict_from):
        r = json.loads(l)
        prev[r["id"]] = r.get("text", "")
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try:
            done.add(json.loads(l)["id"])
        except Exception:
            pass
lock = threading.Lock()
t_start = time.time()
STOP = os.path.expanduser("~/p9b/STOP_LOAD")


def one(r):
    if a.deadline_s and time.time() - t_start > a.deadline_s:
        return
    if os.path.exists(STOP):
        return
    body = {"model": "DeepSeek-V4.1-Flash-1214", "messages": [{"role": "user", "content": r["prompt"]}],
            "max_tokens": a.max_tokens, "temperature": 0, "top_p": 1, "seed": 1, "stream": False}
    if a.thinking_mode == "kwargs":
        body["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
    elif a.thinking_mode == "anthropic":
        body["thinking"] = {"type": "disabled"}
    elif a.thinking_mode == "effort":
        body["reasoning_effort"] = "none"
    if a.predict_from:
        if r["id"] not in prev:
            return
        body["prediction"] = {"type": "content", "content": prev[r["id"]]}
    rq = urllib.request.Request("http://127.0.0.1:8888/v1/chat/completions", json.dumps(body).encode(),
                                {"Content-Type": "application/json", "Authorization": "Bearer " + K})
    t0 = time.time()
    try:
        with op.open(rq, timeout=1800) as resp:
            d = json.load(resp)
        m = d["choices"][0]["message"]
        out = {"id": r["id"], "text": m.get("content") or "", "reasoning_chars": len(m.get("reasoning_content") or m.get("reasoning") or ""),
               "finish": d["choices"][0].get("finish_reason"), "usage": d.get("usage"), "wall_s": round(time.time() - t0, 3),
               "t0": t0}
    except Exception as e:  # noqa: BLE001
        out = {"id": r["id"], "error": repr(e)[:300], "wall_s": round(time.time() - t0, 3), "t0": t0}
    with lock:
        with open(a.out, "a") as f:
            f.write(json.dumps(out) + "\n")


todo = [r for r in rows if r["id"] not in done]
print("todo", len(todo), "par", a.par, flush=True)
with ThreadPoolExecutor(a.par) as ex:
    list(ex.map(one, todo))
print("finished in %.0fs" % (time.time() - t_start), flush=True)
