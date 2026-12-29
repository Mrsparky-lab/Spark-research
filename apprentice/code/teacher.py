"""Part 7/7b step 1: build the task stream + held-out sets, and pre-generate the teacher's (14B, greedy) outputs
for every task once. The teacher is deterministic (greedy), so the day loop can look up 'what the master would
have said' for any deferred task instead of re-running it."""
import sys, os, json, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM

DAYS, CODE_PER_DAY, CHAT_PER_DAY = 6, 100, 20
HELD_CODE, HELD_CHAT = 100, 40
random.seed(7)
tok = AutoTokenizer.from_pretrained(SMALL)

mb = []
# same order as Part 7: prompt/train/validation splits (sorted), then test
for f in sorted(x for x in glob.glob(W + "/data/mbpp/full/*.parquet") if "/test-" not in x) + [W4 + "/data/mbpp/full/test-00000-of-00001.parquet"]:
    mb += pq.read_table(f).to_pylist()
for r in mb:
    r["test_list"] = list(r["test_list"]); r.pop("challenge_test_list", None)
random.shuffle(mb)
held_code = mb[:HELD_CODE]
stream_code = mb[HELD_CODE:HELD_CODE + DAYS * CODE_PER_DAY]
he = pq.read_table(W4 + "/data/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet").to_pylist()

uc = pq.read_table(glob.glob(W4 + "/data/ultrachat_200k/data/test_sft-*.parquet")[0], columns=["prompt"]).to_pylist()
uc = [r["prompt"] for r in uc if 20 < len(r["prompt"]) < 1500]
random.shuffle(uc)
held_chat = uc[:HELD_CHAT]
stream_chat = uc[HELD_CHAT:HELD_CHAT + DAYS * CHAT_PER_DAY]

wt = pq.read_table(W4 + "/data/wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet").column("text").to_pylist()
wiki = "".join(wt[:4000])
wiki_ids = tok(wiki)["input_ids"][:32768]

tasks = {"held_code": held_code, "stream_code": stream_code, "he": he, "held_chat": held_chat,
         "stream_chat": stream_chat, "wiki_ids": wiki_ids,
         "cfg": {"days": DAYS, "code_per_day": CODE_PER_DAY, "chat_per_day": CHAT_PER_DAY}}
json.dump(tasks, open(W + "/out/tasks.json", "w"))
print("tasks", {k: len(v) for k, v in tasks.items() if isinstance(v, list)}, flush=True)

jobs_main, jobs_rat = [], []  # (key, user_text, max_new, stop)
for i, r in enumerate(stream_code):
    jobs_main.append((f"sc{i}:ans", mbpp_user(r, ANS_INSTR), 384, True))
    jobs_rat.append((f"sc{i}:rat", mbpp_user(r, RAT_INSTR), 448, True))
for i, r in enumerate(held_code):
    jobs_main.append((f"hc{i}:ans", mbpp_user(r, ANS_INSTR), 384, True))
for i, r in enumerate(he):
    jobs_main.append((f"he{i}:ans", he_user(r), 384, True))
chat_jobs = [(f"st{i}:chat", p, 256, False) for i, p in enumerate(stream_chat)] + \
            [(f"ht{i}:chat", p, 256, False) for i, p in enumerate(held_chat)]
NJ = len(jobs_main) + len(jobs_rat) + len(chat_jobs)

model = AutoModelForCausalLM.from_pretrained(BIG, dtype=torch.bfloat16, device_map="cuda").eval()
out = {}
t0 = time.time()
ndone = 0


def run_group(js, mx, isc, bs):
    global ndone
    prompts = [chat_ids(tok, j[1]) for j in js]
    base = ndone

    def prog(a, b):
        open(W + "/out/progress_teacher.txt", "w").write(f"{base + a} {NJ} {time.time() - t0:.0f}\n")
    res = generate(model, tok, prompts, mx, code_stop if isc else None, bs=bs, prog=prog)
    for j, r in zip(js, res):
        out[j[0]] = {"ids": r["ids"], "text": r["text"], "eos": r["hit_eos"]}
    ndone += len(js)
    json.dump(out, open(W + "/out/teacher.json.tmp", "w")); os.replace(W + "/out/teacher.json.tmp", W + "/out/teacher.json")
    print("group", mx, isc, len(js), f"{time.time() - t0:.0f}s", flush=True)


RESUME = os.path.exists(W + "/out/teacher_ref.json")
if RESUME:  # code+chat answers already done (run was stopped during the rationale phase)
    out = json.load(open(W + "/out/teacher.json")); ndone = len(out)
    ref = json.load(open(W + "/out/teacher_ref.json"))
else:
  run_group(jobs_main, 384, True, 96)
  run_group(chat_jobs, 256, False, 80)
  sc = run_tests([mbpp_prog(r, out[f"sc{i}:ans"]["text"]) for i, r in enumerate(stream_code)])
  hc = run_tests([mbpp_prog(r, out[f"hc{i}:ans"]["text"]) for i, r in enumerate(held_code)])
  hep = run_tests([he_prog(r, out[f"he{i}:ans"]["text"]) for i, r in enumerate(he)])
  ref = {"stream_code_pass": sc, "held_code_pass": hc, "he_pass": hep,
         "summary": {"stream_ans": float(np.mean(sc)), "held": float(np.mean(hc)), "he": float(np.mean(hep)),
                     "gen_tokens_main": sum(len(v["ids"]) for v in out.values()), "wall_s_main": time.time() - t0}}
  json.dump(ref, open(W + "/out/teacher_ref.json", "w"))
  print("teacher ref", ref["summary"], flush=True)
NRAT = int(os.environ.get("P7_RAT_N", len(jobs_rat)))
jobs_rat = jobs_rat[:NRAT]; NJ = ndone + NRAT
run_group(jobs_rat, 448, True, 64)
scr = run_tests([mbpp_prog(r, out[f"sc{i}:rat"]["text"]) for i, r in enumerate(stream_code[:NRAT])])
ref["stream_code_rat_pass"] = scr
ref["summary"].update({"stream_rat": float(np.mean(scr)), "rat_eos_or_fence": float(np.mean([code_stop(out[f"sc{i}:rat"]["text"]) for i in range(NRAT)])), "rat_n": NRAT,
                       "gen_tokens_all": sum(len(v["ids"]) for v in out.values()), "wall_s_all": time.time() - t0})
json.dump(ref, open(W + "/out/teacher_ref.json", "w"))
print("teacher ref", ref["summary"], flush=True)
