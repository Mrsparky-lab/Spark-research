#!/usr/bin/env python3
"""Part 11d: speed + greedy-agreement client for any OpenAI-compatible server.
usage: speed.py --base URL --model NAME --out DIR [--reps 3] [--extra JSON]
Writes DIR/agree.jsonl (8 fixed greedy answers), DIR/speed.json (decode code/chat, prefill 4K)."""
import argparse, json, os, time, urllib.request, random

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--extra", default="{}")
ap.add_argument("--ctxfile", default=os.path.expanduser("~/p11b/evaldata/wt2-test.txt"))
ap.add_argument("--skip-agree", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
EXTRA = json.loads(a.extra)

AGREE = [
    ("code", "Write a Python function `merge_intervals(intervals)` that merges overlapping closed intervals and returns them sorted."),
    ("code", "Write a C function that reverses a singly linked list in place. Include the struct definition."),
    ("code", "Explain what this Python does and fix the bug:\n\ndef avg(xs):\n    return sum(xs) / len(xs) if xs else sum(xs) / len(xs)"),
    ("code", "Write a SQL query that returns the top 3 customers by total order value from tables customers(id, name) and orders(id, customer_id, amount)."),
    ("chat", "What are three practical tips for sleeping better? Keep it short."),
    ("chat", "Explain to a ten-year-old why the sky is blue."),
    ("chat", "Write a four-line poem about a lighthouse in winter."),
    ("chat", "Summarise the main causes of the First World War in one paragraph."),
]
CODE = "Write a complete, well-commented Python module implementing an LRU cache class with get, put, delete and resize methods, plus unit tests using unittest."
CHAT = "Write a friendly, detailed travel guide for a first-time visitor spending three days in Lisbon: where to stay, what to eat, what to see each day, and how to get around."


def post(body, stream=False):
    body = {"model": a.model, "temperature": 0, **body, **EXTRA}
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(a.base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=1800)


def stream_run(msgs, max_tokens):
    t0 = time.time(); first = None; last = None; n_chunks = 0; usage = None; text = []
    with post({"messages": msgs, "max_tokens": max_tokens}, stream=True) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"): continue
            data = line[5:].strip()
            if data == "[DONE]": break
            d = json.loads(data)
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "") + (delta.get("reasoning") or "")
                if piece:
                    now = time.time()
                    if first is None: first = now
                    last = now; n_chunks += 1; text.append(piece)
    ntok = (usage or {}).get("completion_tokens") or n_chunks
    ptok = (usage or {}).get("prompt_tokens")
    dec = (ntok - 1) / (last - first) if first and last and last > first else None
    return {"ttft": (first - t0) if first else None, "completion_tokens": ntok, "prompt_tokens": ptok,
            "chunks": n_chunks, "decode_tps": dec, "wall": time.time() - t0, "text": "".join(text)}


res = {"model": a.model, "extra": EXTRA}
if not a.skip_agree:
    with open(os.path.join(a.out, "agree.jsonl"), "w") as fh:
        for i, (kind, p) in enumerate(AGREE):
            r = json.load(post({"messages": [{"role": "user", "content": p}], "max_tokens": 128}))
            msg = r["choices"][0]["message"]
            fh.write(json.dumps({"i": i, "kind": kind, "text": msg.get("content") or "",
                                 "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
                                 "usage": r.get("usage")}) + "\n")
# warm-up
stream_run([{"role": "user", "content": "Say hello."}], 16)
for name, p in (("code", CODE), ("chat", CHAT)):
    runs = [stream_run([{"role": "user", "content": p}], 512) for _ in range(a.reps)]
    for x in runs: x.pop("text")
    res["decode_" + name] = runs
    tps = sorted(x["decode_tps"] for x in runs if x["decode_tps"])
    res["decode_" + name + "_median"] = tps[len(tps) // 2] if tps else None
# prefill: ~4K tokens of WikiText, a fresh random head each time so no prefix cache applies
txt = open(a.ctxfile).read()
pf = []
for k in range(a.reps):
    off = random.Random(k + 11).randrange(0, len(txt) - 20000)
    doc = f"[{random.random():.6f}] " + txt[off: off + 15500]
    r = stream_run([{"role": "user", "content": doc + "\n\nIn one word, what is this text about?"}], 4)
    r.pop("text"); pf.append(r)
res["prefill"] = pf
v = sorted(x["prompt_tokens"] / x["ttft"] for x in pf if x["ttft"] and x["prompt_tokens"])
res["prefill_median_tps"] = v[len(v) // 2] if v else None
json.dump(res, open(os.path.join(a.out, "speed.json"), "w"), indent=1)
print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in res.items() if k.endswith("median") or k.endswith("_tps")}))
