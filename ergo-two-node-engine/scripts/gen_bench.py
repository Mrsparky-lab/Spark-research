# p13c: greedy generations via llama-server /completion; prints tok/s + saves texts for identity checks
# usage: gen_bench.py PORT TAG OUT.json [N_PREDICT] [EXTRA_JSON]   (EXTRA_JSON e.g. '{"speculative.type":"none"}')
import json, sys, time, urllib.request
port, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 256
extra = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
prompts = [
 ("code", "import math\n\ndef is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n"),
 ("prose", "The history of the steam engine began"),
 ("list", "Here are ten tips for keeping a small garden healthy:\n1."),
 ("math", "Question: A train travels 240 km in 3 hours. What is its average speed in km/h? Explain step by step.\nAnswer:"),
 ("code2", "def quicksort(arr):\n    \"\"\"Sort a list using quicksort.\"\"\"\n"),
]
res = []
for name, p in prompts:
    body = json.dumps({"prompt": p, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 1, **extra}).encode()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=1800))
    tm = r.get("timings", {})
    row = {"tag": tag, "prompt": name, "tok_s": tm.get("predicted_per_second"), "n": tm.get("predicted_n"), "pp_tok_s": tm.get("prompt_per_second"),
           "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"), "wall": round(time.time() - t, 1), "text": r["content"]}
    res.append(row)
    print(f"{tag} {name}: {row['tok_s']:.2f} tok/s n={row['n']} draft {row['draft_acc']}/{row['draft_n']}", flush=True)
json.dump(res, open(out, "w"), indent=1)
tot_n = sum(r["n"] for r in res); tot_t = sum(r["n"] / r["tok_s"] for r in res)
acc = sum(r["draft_acc"] or 0 for r in res); dn = sum(r["draft_n"] or 0 for r in res)
print(f"{tag} OVERALL {tot_n / tot_t:.2f} tok/s over {tot_n} tokens, draft accepted {acc}/{dn}")
