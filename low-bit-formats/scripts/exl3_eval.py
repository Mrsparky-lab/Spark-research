#!/usr/bin/env python3
"""Part 15: evaluate an EXL3 model with the SAME tests as Part 11c (llama.cpp).
modes:
  kld   --base FILE           KL vs a llama.cpp --kl-divergence-base file (same tokens, same scored positions)
  ppl   --text FILE           WikiText-2 perplexity, 2048-token chunks, second half scored (llama.cpp style)
  bench                       decode tok/s (128 tokens after a 512-token prompt, 3 repeats), prompt tok/s
  serve --port P              minimal OpenAI /v1/chat/completions (greedy) for humaneval_run.py
Prints one JSON line per mode.
"""
import argparse, json, math, os, struct, sys, time
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["kld", "ppl", "bench", "serve"])
ap.add_argument("--model", required=True)
ap.add_argument("--base")
ap.add_argument("--text")
ap.add_argument("--chunks", type=int, default=0)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--port", type=int, default=18412)
ap.add_argument("--cache", type=int, default=8192)
a = ap.parse_args()

from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import ArgmaxSampler

config = Config.from_directory(a.model)
model = Model.from_config(config)
need_cache = a.mode in ("bench", "serve")
cache = Cache(model, max_num_tokens=a.cache) if need_cache else None
model.load(progressbar=False)
tok = Tokenizer.from_config(config)
dev = model.device if hasattr(model, "device") else "cuda:0"


def fwd_logits(ids):
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    with torch.inference_mode():
        out = model.forward(x, {"attn_mode": "flash_attn_nc"})
    return out[0].float()


def log_softmax_np(t, n_vocab):
    return torch.log_softmax(t[:, :n_vocab], dim=-1)


if a.mode == "kld":
    f = open(a.base, "rb")
    assert f.read(8) == b"_logits_"
    n_ctx, = struct.unpack("<i", f.read(4)); n_vocab, n_chunk = struct.unpack("<ii", f.read(8))
    toks = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32).reshape(n_chunk, n_ctx)
    nv = 2 * ((n_vocab + 1) // 2) + 4
    first = n_ctx // 2; npos = n_ctx - 1 - first
    if a.chunks: n_chunk = min(n_chunk, a.chunks)
    klds = []; klds_all = []; same = 0; tot = 0; nll = 0.0; nll_b = 0.0
    for c in range(n_chunk):
        raw = np.frombuffer(f.read(2 * npos * nv), dtype=np.uint16).reshape(npos, nv)
        hdr = raw[:, :4].copy().view(np.float32)  # scale, min_log_prob
        q = torch.from_numpy(raw[:, 4:4 + n_vocab].astype(np.float32)).to(dev)
        sc = torch.from_numpy(hdr[:, 0].copy()).to(dev).unsqueeze(1); mn = torch.from_numpy(hdr[:, 1].copy()).to(dev).unsqueeze(1)
        lp_b = sc * q + mn
        lg = fwd_logits(toks[c].tolist()).to(dev)
        lp = log_softmax_np(lg[first:n_ctx - 1], n_vocab)
        p_b = lp_b.exp()
        # same rule as llama.cpp: base terms with log p <= -16 are skipped
        kl = torch.where(lp_b > -16.0, p_b * (lp_b - lp), torch.zeros_like(lp_b)).sum(-1)
        kl_all = (p_b * (lp_b - lp)).sum(-1); klds_all.append(kl_all.cpu())
        klds.append(kl.cpu())
        same += int((lp_b.argmax(-1) == lp.argmax(-1)).sum()); tot += npos
        tgt = torch.from_numpy(toks[c, first + 1:n_ctx].astype(np.int64)).to(dev)
        nll += float(-lp.gather(1, tgt[:, None]).sum()); nll_b += float(-lp_b.gather(1, tgt[:, None]).sum())
        print(f"chunk {c+1}/{n_chunk} kld {float(torch.cat(klds).mean()):.5f}", file=sys.stderr, flush=True)
    k = torch.cat(klds)
    print(json.dumps({"mode": "kld", "base": os.path.basename(a.base), "chunks": n_chunk, "mean_kld": float(k.mean()),
                      "kld_se": float(k.std() / math.sqrt(len(k))), "median_kld": float(k.median()), "mean_kld_no_cutoff": float(torch.cat(klds_all).mean()), "same_top": same / tot,
                      "ppl": math.exp(nll / tot), "ppl_base": math.exp(nll_b / tot)}))

elif a.mode == "ppl":
    ids = tok.encode(open(a.text, encoding="utf-8").read())[0].tolist()
    n = a.chunks or 40; first = a.ctx // 2; nll = 0.0; cnt = 0
    for c in range(n):
        seg = ids[c * a.ctx:(c + 1) * a.ctx]
        if len(seg) < a.ctx: break
        lp = torch.log_softmax(fwd_logits(seg), -1)
        tgt = torch.tensor(seg[first + 1:], device=lp.device)
        nll += float(-lp[first:a.ctx - 1].gather(1, tgt[:, None]).sum()); cnt += len(tgt)
    print(json.dumps({"mode": "ppl", "chunks": c + 1, "ctx": a.ctx, "ppl": math.exp(nll / cnt), "n_tokens_text": len(ids)}))

else:
    gen = Generator(model=model, cache=cache, tokenizer=tok)

    def chat_ids(messages):
        return tok.hf_render_chat_template(messages, add_generation_prompt=True, enable_thinking=False)

    def run(prompt_ids, max_new):
        job = Job(input_ids=prompt_ids, max_new_tokens=max_new, sampler=ArgmaxSampler(),
                  stop_conditions=[tok.eos_token_id] + list(config.read_cfg(list, "eos_token_id", []) or []))
        gen.enqueue(job)
        out_ids = []; t0 = time.time(); t_first = None; text = ""
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                if r.get("stage") != "streaming": continue
                if t_first is None and (r.get("text") or r.get("token_ids") is not None): t_first = time.time()
                text += r.get("text", "")
                if r.get("token_ids") is not None: out_ids += r["token_ids"].flatten().tolist()
                if r.get("eos"): stats = r
        t1 = time.time()
        n_out = stats.get("new_tokens", len(out_ids))
        tps = stats.get("new_tokens", 0) / stats["time_generate"] if stats.get("time_generate") else None
        pps = stats.get("prompt_tokens", 0) / stats["time_prefill"] if stats.get("time_prefill") else None
        return text, n_out, tps, pps, stats

    if a.mode == "bench":
        rng = np.random.default_rng(0)
        res = []
        for r in range(4):
            ids = torch.tensor(rng.integers(1000, 30000, 512), dtype=torch.long).unsqueeze(0)
            job = Job(input_ids=ids, max_new_tokens=128, sampler=ArgmaxSampler(), stop_conditions=[])
            gen.enqueue(job); st = None
            while gen.num_remaining_jobs():
                for x in gen.iterate():
                    if x.get("eos"): st = x
            if r: res.append((st["prompt_tokens"] / st["time_prefill"], st["new_tokens"] / st["time_generate"]))
        print(json.dumps({"mode": "bench", "pp512": float(np.mean([x[0] for x in res])), "tg128": float(np.mean([x[1] for x in res])),
                          "runs": res, "gpu_mem_alloc_gib": torch.cuda.max_memory_allocated() / 2**30}))
    else:
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class H(BaseHTTPRequestHandler):
            def log_message(self, *x): pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode(); self.send_response(code)
                self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
                self.end_headers(); self.wfile.write(b)

            def do_GET(self):
                self._send(200, {"status": "ok"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = chat_ids(body["messages"])
                ids = tok.encode(text, encode_special_tokens=True, add_bos=False)
                out, n_out, tps, pps, st = run(ids, int(body.get("max_tokens", 1024)))
                self._send(200, {"choices": [{"message": {"role": "assistant", "content": out}, "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": int(ids.shape[-1]), "completion_tokens": n_out},
                                 "timings": {"predicted_per_second": tps, "predicted_n": n_out, "prompt_per_second": pps}})

        print(json.dumps({"mode": "serve", "port": a.port}), flush=True)
        HTTPServer(("127.0.0.1", a.port), H).serve_forever()
