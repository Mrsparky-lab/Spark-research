"""Part 12: Qwen4-35B-A3B MLX baselines on an M5 Max laptop (48 GB).

usage: python bench_qwen.py MODEL_DIR OUT_DIR [--steps speed,ppl,he] [--he-n 164]
  speed: decode tok/s at ~256 and ~4K context (128 greedy tokens), prefill tok/s at 4K, peak memory
  ppl:   WikiText-2 test, 40 chunks x 2048 tokens, NLL over the 2nd half of each chunk
         (same protocol as llama-perplexity, used in Part 11)
  he:    HumanEval pass@1, greedy, thinking off; prompt/extraction identical to Part 11's harness;
         tests run in a network-less sandbox-exec profile, 15 s per problem.
Pauses (polls every 5 min) whenever the laptop is on battery.
"""
import argparse, json, math, os, re, subprocess, sys, time
import mlx.core as mx
from mlx_lm import load, stream_generate

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--steps", default="speed,ppl,he")
ap.add_argument("--he-n", type=int, default=164)
ap.add_argument("--data", default=os.path.expanduser("~/mrsparky/data"))
ap.add_argument("--mem-gb", type=float, default=36)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
mx.set_memory_limit(int(a.mem_gb * (1 << 30)))
mx.set_wired_limit(int(min(a.mem_gb, 34) * (1 << 30)))
LOG = open(os.path.join(a.out, "log.txt"), "a")


def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, x)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def on_ac():
    while "AC Power" not in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout:
        log("on battery - pausing 5 min"); time.sleep(300)


def save(name, obj):
    json.dump(obj, open(os.path.join(a.out, name), "w"), indent=1)


# Shim for oQ (oMLX) builds: their n-gram table shards are already affine-quantised (uint32)
# but still carry the source's per-table fp8 "weight_scale" (=1.0 in the builds we use).
# The mlx-lm Qwen4 PR assumes fp8 shards whenever that key exists. Fold the scale into the
# affine scales/biases and drop the key; for plain builds this is a no-op.
from mlx_lm.models.qwen4_exp import checkpoint as _ck
_orig_sanitize = _ck.sanitize


def _sanitize(model, weights):
    for k in [k for k in weights if k.endswith("ngram_embedding.weight_scale")]:
        p = k.removesuffix("weight_scale")
        if weights.get(p + "shards.0.weight") is not None and weights[p + "shards.0.weight"].dtype == mx.uint32:
            sc = weights.pop(k).astype(mx.float32)
            for q in [q for q in weights if q.startswith(p + "shards.") and q.endswith((".scales", ".biases"))]:
                weights[q] = (weights[q].astype(mx.float32) * sc).astype(weights[q].dtype)
    return _orig_sanitize(model, weights)


_ck.sanitize = _sanitize

on_ac()
mx.reset_peak_memory()
t0 = time.time()
model, tok = load(a.model)
mx.eval(model.parameters())
res = {"model": os.path.basename(a.model.rstrip("/")), "load_s": round(time.time() - t0, 1),
       "weights_active_GB": round(mx.get_active_memory() / 1e9, 2),
       "disk_GB": round(sum(os.path.getsize(os.path.join(a.model, f)) for f in os.listdir(a.model) if f.endswith(".safetensors")) / 1e9, 2)}
log("loaded", res)
text = open(os.path.join(a.data, "wt2-test.txt")).read()
ids = tok.encode(text)
steps = a.steps.split(",")

if "speed" in steps:
    on_ac()
    sp = {}
    for ctx in (256, 4096):
        prompt = ids[10000:10000 + ctx]
        best = None
        for rep in range(2):  # 1st rep warms up
            mx.reset_peak_memory(); last = None
            for r in stream_generate(model, tok, prompt, max_tokens=128):
                last = r
            best = last
        sp[f"ctx{ctx}"] = {"prompt_tokens": best.prompt_tokens, "prefill_tps": round(best.prompt_tps, 1),
                           "decode_tps": round(best.generation_tps, 1), "gen_tokens": best.generation_tokens,
                           "peak_mem_GB": round(best.peak_memory, 2)}
        log("speed", ctx, sp[f"ctx{ctx}"])
    res["speed"] = sp; save("speed.json", res)

if "ppl" in steps:
    on_ac()
    C, N = 2048, 40
    nll, cnt = 0.0, 0
    mx.reset_peak_memory(); t0 = time.time()
    for i in range(N):
        x = mx.array(ids[i * C:(i + 1) * C])[None]
        logits = model(x)[0, C // 2 - 1:-1].astype(mx.float32)
        tgt = x[0, C // 2:]
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        v = -mx.take_along_axis(lp, tgt[:, None], axis=-1).sum()
        nll += v.item(); cnt += tgt.size
    p = {"wikitext2_ppl": round(math.exp(nll / cnt), 4), "chunks": N, "ctx": C, "scored_tokens": cnt,
         "seconds": round(time.time() - t0, 1), "peak_mem_GB": round(mx.get_peak_memory() / 1e9, 2)}
    log("ppl", p); res["ppl"] = p; save("ppl.json", p)

if "he" in steps:
    probs = [json.loads(l) for l in open(os.path.join(a.data, "humaneval.jsonl"))][: a.he_n]
    SYS = "You are a careful Python programmer."
    gpath = os.path.join(a.out, "he_generations.jsonl")
    done = {}
    if os.path.exists(gpath):
        for l in open(gpath):
            d = json.loads(l); done[d["task_id"]] = d
    fh = open(gpath, "a")
    for k, p in enumerate(probs):
        if p["task_id"] in done:
            continue
        if k % 10 == 0:
            on_ac()
        msg = [{"role": "system", "content": SYS},
               {"role": "user", "content": "Complete the following Python function. Reply with the complete function "
                "(including the signature and any needed imports) in a single ```python code block, no explanation.\n\n" + p["prompt"]}]
        prompt = tok.apply_chat_template(msg, add_generation_prompt=True, enable_thinking=False)
        out, last = [], None
        for r in stream_generate(model, tok, prompt, max_tokens=1024):
            out.append(r.text); last = r
        d = {"task_id": p["task_id"], "text": "".join(out), "gen_tokens": last.generation_tokens,
             "decode_tps": round(last.generation_tps, 1)}
        fh.write(json.dumps(d) + "\n"); fh.flush(); done[p["task_id"]] = d
        if k % 20 == 0:
            log("he", k, p["task_id"], d["gen_tokens"], d["decode_tps"])

    def extract(p, text):
        m = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
        code = max(m, key=len) if m else text
        if ("def " + p["entry_point"]) not in code:
            code = p["prompt"] + code
        hdr = "\n".join(l for l in p["prompt"].splitlines() if l.startswith(("import ", "from ")))
        return hdr + "\n" + code

    sbx = os.path.abspath(os.path.join(a.out, "sbx")); os.makedirs(sbx, exist_ok=True)
    prof = os.path.join(sbx, "deny.sb")
    open(prof, "w").write('(version 1)(allow default)(deny network*)(deny file-write*)'
                          f'(allow file-write* (subpath "{sbx}") (literal "/dev/null"))\n')
    passed = {}
    for i, p in enumerate(probs):
        fn = os.path.join(sbx, f"t{i:03d}.py")
        open(fn, "w").write(extract(p, done[p["task_id"]]["text"]) + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n")
        try:
            r = subprocess.run(["sandbox-exec", "-f", prof, sys.executable, "-I", fn], capture_output=True, timeout=15, cwd=sbx)
            passed[p["task_id"]] = r.returncode == 0
        except subprocess.TimeoutExpired:
            passed[p["task_id"]] = False
    tps = sorted(d["decode_tps"] for d in done.values() if d["gen_tokens"] >= 64)
    h = {"n": len(probs), "passed": sum(passed.values()), "pass@1": round(sum(passed.values()) / len(probs), 4),
         "completion_tokens": sum(d["gen_tokens"] for d in done.values()),
         "median_decode_tps": tps[len(tps) // 2] if tps else None, "per_task": passed,
         "note": "tests run with the venv python 3.12 under sandbox-exec (no network, writes only to sbx)"}
    save("he_summary.json", h); res["he"] = {k: v for k, v in h.items() if k != "per_task"}
    log("he", res["he"])

save("summary.json", res)
log("done")
