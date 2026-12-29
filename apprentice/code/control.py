"""Part 7/7b control: the day-0 apprentice (no sleep) on every day's stream tasks: pass rate, gate deferral,
served quality and speculative stats. Separates 'the apprentice learned' from 'that day's tasks were easier'."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained(SMALL)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
T = json.load(open(W + "/out/tasks.json"))
TE = json.load(open(W + "/out/teacher.json"))
REF = json.load(open(W + "/out/teacher_ref.json"))
A = json.load(open(W + "/out/arm_" + os.environ.get("P7_THR_ARM", "main-lr5e-6") + ".json"))  # 7b: ans-lr5e-6 (same day-0 model)
THR = A["thr_code"]
e = AutoModelForCausalLM.from_pretrained(SMALL, dtype=torch.bfloat16).to(DEV).eval()


def tg(k):
    return TE[k]["ids"] + ([IM_END] if TE[k]["eos"] else [])


def tpp(xs):
    n = p = 0
    for x in xs:
        a, b = spec_sim(x["match"], x["ent"], th=1.0); n += a; p += b
    return n / p


P = [chat_ids(tok, mbpp_user(r, ANS_INSTR)) for r in T["stream_code"]]
Pt = [chat_ids(tok, p) for p in T["stream_chat"]]
g = generate(e, tok, P, 384, code_stop, bs=120, stats=True)
ok = run_tests([mbpp_prog(r, y["text"]) for r, y in zip(T["stream_code"], g)])
sc = tf_score(e, P, [tg(f"sc{i}:ans") for i in range(len(P))])
st = tf_score(e, Pt, [tg(f"st{i}:chat") for i in range(len(Pt))])
out = []
for d in range(6):
    s = slice(d * 100, (d + 1) * 100)
    c = [float(np.mean([1 - p for p in y["maxp"]])) if y["maxp"] else 1.0 for y in g[s]]
    df = [x > THR for x in c]
    tp = REF["stream_code_pass"][s]
    out.append({"day": d + 1, "app_pass": float(np.mean(ok[s])), "defer": float(np.mean(df)),
                "served": float(np.mean([t if f else a for a, t, f in zip(ok[s], tp, df)])),
                "teacher": float(np.mean(tp)), "stream_tpp": tpp(sc[s]),
                "stream_agree": sum(sum(x["match"]) for x in sc[s]) / sum(len(x["match"]) for x in sc[s]),
                "chat_tpp": tpp(st[d * 20:(d + 1) * 20])})
    print(out[-1], flush=True)
json.dump(out, open(W + "/out/control_day0.json", "w"), indent=1)
