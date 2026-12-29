"""Part 7/7b step 2: the apprentice loop for one arm.
7b additions: P7_LORA=<rank> trains LoRA adapters (all attention + MLP projections, alpha = 2*rank) instead of a full
fine-tune and merges them for serving; per-task records for gate calibration (confidence at a temperature grid,
acceptance along the master's answer, held-out NLL of master answers at each temperature).
usage: apprentice.py <arm> <gate_frac> <rationale 0|1> <replay 0|1> <logall 0|1>
Per day d=1..D: apprentice answers the day's tasks; a confidence gate (mean 1-maxprob over its own answer, threshold
fixed on day 0 so that gate_frac of held-out tasks defer) sends unsure tasks to the teacher; teacher answers are logged;
'sleep' = full fine-tune of the 0.5B on the day's log (+ replay of older logs). Held-out evals after every sleep."""
import sys, os, json, time, random, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM

ARM, GATE, RAT, REPLAY, LOGALL = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
LR, EPOCHS, BS, ACC = float(os.environ.get("P7_LR", 2e-5)), 2, 4, 2  # micro-batch 4 x 2 accumulation = 8
OUT = W + f"/out/arm_{ARM}.json"
PROG = W + f"/out/progress_{ARM}.txt"
random.seed(1); torch.manual_seed(1)
tok = AutoTokenizer.from_pretrained(SMALL)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
T = json.load(open(W + "/out/tasks.json"))
TE = json.load(open(W + "/out/teacher.json"))
MINI = bool(os.environ.get("P7_MINI"))
D, CPD, HPD = int(os.environ.get("P7_DAYS", T["cfg"]["days"])), T["cfg"]["code_per_day"], T["cfg"]["chat_per_day"]
if MINI:  # dry run: tiny sets, 1 day, fake teacher reference
    D, CPD, HPD = 1, 8, 4
    for k in ("held_code", "he", "held_chat"):
        T[k] = T[k][:6]
    T["wiki_ids"] = T["wiki_ids"][:2048]
    REF = {"stream_code_pass": [False] * 600}
    TE.update({f"{p}{i}:chat": {"ids": [9707], "text": "Hi", "eos": True} for p in ("st", "ht") for i in range(120)})
else:
    REF = json.load(open(W + "/out/teacher_ref.json"))

LORA = int(os.environ.get("P7_LORA", 0))
model = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.float32).to(DEV)
model.config.use_cache = False


class LoRALinear(torch.nn.Module):
    """y = W x + (alpha/r) B A x; W frozen. A ~ N(0, 1/r)-ish (kaiming), B = 0 so training starts at the base model."""
    def __init__(self, base, r):
        super().__init__()
        self.base, self.r, self.scale = base, r, 2.0
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale

    def merged(self):
        lin = copy.deepcopy(self.base)
        with torch.no_grad():
            lin.weight += (self.B @ self.A) * self.scale
        return lin


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
if LORA:
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in list(model.named_modules()):
        for c in TARGETS:
            if hasattr(mod, c) and isinstance(getattr(mod, c), torch.nn.Linear):
                setattr(mod, c, LoRALinear(getattr(mod, c), LORA))
    model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.config.use_cache = False
NTRAIN = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable params", NTRAIN, flush=True)

P_hc = [chat_ids(tok, mbpp_user(r, ANS_INSTR)) for r in T["held_code"]]
P_he = [chat_ids(tok, he_user(r)) for r in T["he"]]
P_ht = [chat_ids(tok, p) for p in T["held_chat"]]
P_sc = [chat_ids(tok, mbpp_user(r, ANS_INSTR)) for r in T["stream_code"]]
P_scr = [chat_ids(tok, mbpp_user(r, RAT_INSTR)) for r in T["stream_code"]]
P_st = [chat_ids(tok, p) for p in T["stream_chat"]]
wid = T["wiki_ids"]
WIKI = [wid[i:i + 1024] for i in range(0, len(wid), 1024)]


def prog(s):
    open(PROG, "w").write(s + "\n")


def auroc(score, bad):
    s, b = np.array(score), np.array(bad, bool)
    if b.all() or (~b).all():
        return None
    r = s.argsort().argsort() + 1
    return float((r[b].sum() - b.sum() * (b.sum() + 1) / 2) / (b.sum() * (~b).sum()))


def conf(g):
    return float(np.mean([1 - p for p in g["maxp"]])) if g["maxp"] else 1.0


def spec_stats(sc):
    tot = sum(len(x["match"]) for x in sc)
    agree = sum(sum(x["match"]) for x in sc) / max(tot, 1)
    o = {"tokens": tot, "agree": agree, "nll": float(sum(sum(x["nll"]) for x in sc) / max(tot, 1))}
    for name, kw in [("k4", {"k": 4}), ("k8", {"k": 8}), ("gate1.0", {"th": 1.0})]:
        n = p = 0
        for x in sc:
            a, b = spec_sim(x["match"], x["ent"], **kw); n += a; p += b
        o["tpp_" + name] = n / max(p, 1)
    return o


def evalm(m):
    """Generation-mode copy in bf16 (as it would be served); LoRA adapters are merged first."""
    e = copy.deepcopy(m)
    if LORA:
        for name, mod in list(e.named_modules()):
            for c in TARGETS:
                if isinstance(getattr(mod, c, None), LoRALinear):
                    setattr(mod, c, getattr(mod, c).merged())
    e = e.to(torch.bfloat16).eval(); e.config.use_cache = True
    return e


def accept_rate(sc):
    """per task: fraction of the master's answer tokens the apprentice would have drafted itself (greedy match)."""
    return [float(np.mean(x["match"])) if x["match"] else 0.0 for x in sc]


def tgt(key):
    t = TE[key]
    return t["ids"] + ([IM_END] if t["eos"] else [])


def heldout_eval(e, day):
    r = {"day": day}
    g = generate(e, tok, P_hc, 384, code_stop, bs=100, stats=True)
    ok = run_tests([mbpp_prog(x, y["text"]) for x, y in zip(T["held_code"], g)])
    r["held_code_pass"] = float(np.mean(ok)); r["held_code_conf"] = [conf(y) for y in g]
    r["held_code_ok"] = ok; r["held_code_confT"] = [y["conf_T"] for y in g]
    r["held_code_auroc"] = auroc(r["held_code_conf"], [not o for o in ok])
    g = generate(e, tok, P_he, 512, code_stop, bs=96)
    r["he_pass"] = float(np.mean(run_tests([he_prog(x, y["text"]) for x, y in zip(T["he"], g)])))
    g = generate(e, tok, P_ht, 256, None, bs=60, stats=True)
    r["held_chat_conf"] = [conf(y) for y in g]
    sc = tf_score(e, P_hc, [tgt(f"hc{i}:ans") for i in range(len(P_hc))])
    r["spec_held_code"] = spec_stats(sc)
    r["held_code_accept"] = accept_rate(sc)
    ntk = sum(len(x["nll"]) for x in sc)
    r["held_code_nllT"] = [sum(x["nll_T"][k] for x in sc) / max(ntk, 1) for k in range(len(TEMPS))]  # per token
    r["spec_he"] = spec_stats(tf_score(e, P_he, [tgt(f"he{i}:ans") for i in range(len(P_he))]))
    r["spec_held_chat"] = spec_stats(tf_score(e, P_ht, [tgt(f"ht{i}:chat") for i in range(len(P_ht))]))
    ws = tf_score(e, [w[:1] for w in WIKI], [w[1:] for w in WIKI], bs=8)
    r["wiki_ppl"] = float(math.exp(sum(sum(x["nll"]) for x in ws) / sum(len(x["nll"]) for x in ws)))
    if day >= 1:  # retention of day-1 tasks
        idx = list(range(CPD))
        g = generate(e, tok, [P_sc[i] for i in idx], 384, code_stop, bs=120)
        r["day1_retention_pass"] = float(np.mean(run_tests([mbpp_prog(T["stream_code"][i], y["text"])
                                                            for i, y in zip(idx, g)])))
    return r


def train(items):
    model.train(); model.config.use_cache = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
    ntok = 0; t0 = time.time(); losses = []
    for ep in range(EPOCHS):
        random.shuffle(items)
        nmb = 0
        for b0 in range(0, len(items), BS):
            B = items[b0:b0 + BS]
            L = max(len(p) + len(t) for p, t in B)
            x = torch.full((len(B), L), 151643, dtype=torch.long); y = torch.full((len(B), L), -100, dtype=torch.long)
            am = torch.zeros_like(x)
            for j, (p, t) in enumerate(B):
                s = p + t; x[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
                y[j, len(p):len(s)] = torch.tensor(t); ntok += len(t)
            x, y, am = x.to(DEV), y.to(DEV), am.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=x, attention_mask=am).logits
            loss = torch.nn.functional.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)), y[:, 1:].reshape(-1))
            del lg
            (loss / ACC).backward(); nmb += 1
            if nmb % ACC == 0 or b0 + BS >= len(items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
    del opt; torch.cuda.empty_cache(); model.eval()
    return {"items": len(items), "target_tokens_x_epochs": ntok, "train_s": time.time() - t0,
            "loss_first": float(np.mean(losses[:5])), "loss_last": float(np.mean(losses[-5:]))}


res = {"arm": ARM, "gate_frac": GATE, "rationale": RAT, "replay": REPLAY, "logall": LOGALL, "lr": LR,
       "epochs": EPOCHS, "lora_rank": LORA, "trainable_params": NTRAIN, "temps": TEMPS, "days": []}
t_start = time.time()
prog(f"day 0/{D} eval")
e = evalm(model)
h0 = heldout_eval(e, 0)
THR_CODE = float(np.quantile(h0["held_code_conf"], 1 - GATE))
THR_CHAT = float(np.quantile(h0["held_chat_conf"], 1 - GATE))
res["thr_code"], res["thr_chat"] = THR_CODE, THR_CHAT
res["days"].append({"held": h0})
buffer = []
json.dump(res, open(OUT, "w"), indent=1)
for d in range(1, D + 1):
    prog(f"day {d}/{D} work")
    ci = list(range((d - 1) * CPD, d * CPD)); ti = list(range((d - 1) * HPD, d * HPD))
    g = generate(e, tok, [P_sc[i] for i in ci], 384, code_stop, bs=120, stats=True)
    ok = run_tests([mbpp_prog(T["stream_code"][i], y["text"]) for i, y in zip(ci, g)])
    cc = [conf(y) for y in g]
    defer = [c > THR_CODE for c in cc]
    scs = tf_score(e, [P_sc[i] for i in ci], [tgt(f"sc{i}:ans") for i in ci])
    tpass = [REF["stream_code_pass"][i] for i in ci]
    served = [tp if df else ap for ap, tp, df in zip(ok, tpass, defer)]
    gt = generate(e, tok, [P_st[i] for i in ti], 256, None, bs=40, stats=True)
    ct = [conf(y) for y in gt]
    defer_t = [c > THR_CHAT for c in ct]
    day = {"day": d, "code_defer_rate": float(np.mean(defer)), "chat_defer_rate": float(np.mean(defer_t)),
           "app_pass": float(np.mean(ok)), "teacher_pass": float(np.mean(tpass)), "served_pass": float(np.mean(served)),
           "app_pass_on_kept": float(np.mean([a for a, df in zip(ok, defer) if not df])) if not all(defer) else None,
           "app_pass_on_deferred": float(np.mean([a for a, df in zip(ok, defer) if df])) if any(defer) else None,
           "conf_auroc": auroc(cc, [not o for o in ok]), "code_conf": cc, "app_ok": ok,
           "code_confT": [y["conf_T"] for y in g], "code_accept": accept_rate(scs), "teacher_ok": tpass,
           "spec_stream_code": spec_stats(scs),
           "spec_stream_chat": spec_stats(tf_score(e, [P_st[i] for i in ti], [tgt(f"st{i}:chat") for i in ti]))}
    # log teacher outputs for deferred (or all) tasks
    log = []
    for i, df in zip(ci, defer):
        if df or LOGALL:
            log.append((P_sc[i], tgt(f"sc{i}:ans")))
            if RAT:
                log.append((P_scr[i], tgt(f"sc{i}:rat")))
    for i, df in zip(ti, defer_t):
        if df or LOGALL:
            log.append((P_st[i], tgt(f"st{i}:chat")))
    items = list(log)
    if REPLAY and buffer:
        items += random.sample(buffer, min(len(buffer), len(log)))
    buffer += log
    prog(f"day {d}/{D} sleep ({len(items)} items)")
    del e; import gc; gc.collect(); torch.cuda.empty_cache()
    day["sleep"] = train(items) if items else {"items": 0}
    prog(f"day {d}/{D} eval")
    e = evalm(model)
    day["held"] = heldout_eval(e, d)
    day["wall_s"] = time.time() - t_start
    res["days"].append(day)
    json.dump(res, open(OUT, "w"), indent=1)
    print(ARM, "day", d, {k: day[k] for k in ("code_defer_rate", "app_pass", "served_pass", "teacher_pass")},
          "held", day["held"]["held_code_pass"], day["held"]["he_pass"], day["held"]["wiki_ppl"],
          day["held"]["spec_held_code"]["tpp_gate1.0"], flush=True)
prog(f"done {D}/{D}")
print("done", time.time() - t_start)
