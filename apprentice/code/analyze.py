"""Part 7 analysis: tables (markdown) + summary.json from arm_*.json and teacher_ref.json.
usage: analyze.py <results_dir>"""
import json, sys, os, glob
import numpy as np

R = sys.argv[1]
ref = json.load(open(os.path.join(R, "teacher_ref.json")))
arms = {os.path.basename(f)[4:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, "arm_*.json")))
        if "mini" not in f}
T_BIG_RES, T_BIG_SSD, T_SMALL = 1 / 7.5, 4.9, 0.005  # quoted from Part 4 (measured there)
out = []
P = lambda s="": out.append(s)
pct = lambda x: "-" if x is None else f"{100 * x:.0f}%"
f2 = lambda x: "-" if x is None else f"{x:.2f}"


def speed(tpp, T):
    return tpp / (T + tpp * T_SMALL)


def day_table(a):
    P("| day | code deferred | chat deferred | apprentice pass (today's tasks, before sleep) | served pass | teacher-only pass | gate AUROC | stream code: agree / tokens per big pass (gated) | stream chat: agree / tok per pass | sleep items / s |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for d in a["days"][1:]:
        sc, st, sl = d["spec_stream_code"], d["spec_stream_chat"], d["sleep"]
        P(f"| {d['day']} | {pct(d['code_defer_rate'])} | {pct(d['chat_defer_rate'])} | {pct(d['app_pass'])} | {pct(d['served_pass'])} | "
          f"{pct(d['teacher_pass'])} | {f2(d['conf_auroc'])} | {pct(sc['agree'])} / {sc['tpp_gate1.0']:.1f} | {pct(st['agree'])} / {st['tpp_gate1.0']:.1f} | "
          f"{sl.get('items', 0)} / {sl.get('train_s', 0):.0f} |")


def held_table(a):
    P("| after day | held-out MBPP pass | HumanEval pass | held-out code agree / tpp k4 / k8 / gated | HumanEval agree / tpp gated | held-out chat agree / tpp gated / NLL | WikiText ppl | day-1 tasks pass (retention) |")
    P("|---|---|---|---|---|---|---|---|")
    for d in a["days"]:
        h = d["held"]; c, e, t = h["spec_held_code"], h["spec_he"], h["spec_held_chat"]
        P(f"| {h['day']} | {pct(h['held_code_pass'])} | {pct(h['he_pass'])} | {pct(c['agree'])} / {c['tpp_k4']:.2f} / {c['tpp_k8']:.2f} / {c['tpp_gate1.0']:.2f} | "
          f"{pct(e['agree'])} / {e['tpp_gate1.0']:.2f} | {pct(t['agree'])} / {t['tpp_gate1.0']:.2f} / {t['nll']:.3f} | {h['wiki_ppl']:.2f} | "
          f"{pct(h.get('day1_retention_pass'))} |")


summ = {"teacher": ref["summary"], "arms": {}}
P("## Teacher reference (measured)")
P(f"teacher-only pass: stream MBPP {pct(ref['summary']['stream_ans'])}, held-out MBPP {pct(ref['summary']['held'])}, HumanEval {pct(ref['summary']['he'])}"
  + (f", stream MBPP with rationale prompt {pct(ref['summary'].get('stream_rat'))}" if 'stream_rat' in ref['summary'] else ""))
for name, a in arms.items():
    if len(a["days"]) < 2:
        continue
    P(); P(f"## arm `{name}` (gate {a['gate_frac']}, rationale {a['rationale']}, replay {a['replay']}, log-all {a['logall']}, lr {a['lr']}); days done {len(a['days']) - 1}")
    P(f"thresholds: code mean(1-maxprob) > {a['thr_code']:.3f}, chat > {a['thr_chat']:.3f}")
    P(); day_table(a); P(); held_table(a)
    d = a["days"]
    s = {"days_done": len(d) - 1,
         "defer": [x["code_defer_rate"] for x in d[1:]], "chat_defer": [x["chat_defer_rate"] for x in d[1:]],
         "app_pass": [x["app_pass"] for x in d[1:]], "served": [x["served_pass"] for x in d[1:]],
         "teacher": [x["teacher_pass"] for x in d[1:]], "auroc": [x["conf_auroc"] for x in d[1:]],
         "stream_agree": [x["spec_stream_code"]["agree"] for x in d[1:]],
         "stream_tpp": [x["spec_stream_code"]["tpp_gate1.0"] for x in d[1:]],
         "held_pass": [x["held"]["held_code_pass"] for x in d], "he_pass": [x["held"]["he_pass"] for x in d],
         "held_agree": [x["held"]["spec_held_code"]["agree"] for x in d],
         "held_tpp_gate": [x["held"]["spec_held_code"]["tpp_gate1.0"] for x in d],
         "held_tpp_k4": [x["held"]["spec_held_code"]["tpp_k4"] for x in d],
         "he_tpp_gate": [x["held"]["spec_he"]["tpp_gate1.0"] for x in d],
         "chat_agree": [x["held"]["spec_held_chat"]["agree"] for x in d],
         "chat_tpp_gate": [x["held"]["spec_held_chat"]["tpp_gate1.0"] for x in d],
         "wiki_ppl": [x["held"]["wiki_ppl"] for x in d],
         "retention": [x["held"].get("day1_retention_pass") for x in d],
         "sleep_s": [x["sleep"].get("train_s", 0) for x in d[1:]],
         "sleep_tokens": [x["sleep"].get("target_tokens_x_epochs", 0) for x in d[1:]]}
    s["speed_res_held"] = [speed(t, T_BIG_RES) for t in s["held_tpp_gate"]]
    s["speed_ssd_held"] = [speed(t, T_BIG_SSD) for t in s["held_tpp_gate"]]
    summ["arms"][name] = s
    P(); P("Modelled speed (**model**; big pass 0.133 s resident / 4.9 s SSD-streamed, small 5 ms/token, both quoted from Part 4) on held-out code, gated speculative:")
    P("| after day | tokens / big pass | tok/s big resident (big-only 7.5) | tok/s big on SSD (naive 0.2) |")
    P("|---|---|---|---|")
    for i, t in enumerate(s["held_tpp_gate"]):
        P(f"| {i} | {t:.2f} | {s['speed_res_held'][i]:.1f} | {s['speed_ssd_held'][i]:.2f} |")

# post-hoc gate analysis on each arm's own per-task records
for name in [n for n in ("main-lr5e-6", "main-lr1.5e-6", "logall-lr5e-6", "main") if n in arms]:
    a = arms[name]
    P(); P(f"## Post-hoc gate analysis, arm `{name}` (same apprentice each day; only the serving threshold varies)")
    P("Re-calibrated = threshold re-set each morning so that 50% of the *held-out* tasks would defer (uses the current apprentice's confidence; no labels).")
    P("| day | fixed day-0 threshold: defer / served | re-calibrated 50%: defer / served | " + " | ".join(f"defer {q}% (lowest-confidence): served" for q in (10, 30, 50, 70, 90)) + " | teacher-only | apprentice alone |")
    P("|---|---|---|" + "---|" * 7)
    rec = []
    for i, d in enumerate(a["days"][1:]):
        cc, ok = np.array(d["code_conf"]), np.array(d["app_ok"], bool)
        tp = np.array(ref["stream_code_pass"][(d["day"] - 1) * len(cc): d["day"] * len(cc)], bool)
        hconf = np.array(a["days"][i]["held"]["held_code_conf"])  # held-out conf of the same model (evaluated after previous sleep)
        thr_r = np.quantile(hconf, 0.5)
        dfr = cc > thr_r
        sr = float(np.mean(np.where(dfr, tp, ok)))
        rec.append({"day": d["day"], "recal_defer": float(dfr.mean()), "recal_served": sr})
        row = []
        for q in (10, 30, 50, 70, 90):
            thr = np.quantile(cc, 1 - q / 100)
            row.append(pct(float(np.mean(np.where(cc > thr, tp, ok)))))
        P(f"| {d['day']} | {pct(d['code_defer_rate'])} / {pct(d['served_pass'])} | {pct(float(dfr.mean()))} / {pct(sr)} | " + " | ".join(row)
          + f" | {pct(float(tp.mean()))} | {pct(float(ok.mean()))} |")
    if name in summ["arms"]:
        summ["arms"][name]["recalibrated_gate"] = rec
cf = os.path.join(R, "control_day0.json")
if os.path.exists(cf):
    C = json.load(open(cf)); summ["control_day0"] = C
    P(); P("## No-learning control vs arms on each day's new tasks (stream, before that night's sleep)")
    P("Control = the day-0 apprentice on every day's tasks (same fixed gate). Tokens per big pass = gated speculative (entropy > 1.0 or 32 drafts).")
    names = [n for n in ("main", "main-lr5e-6", "main-lr1.5e-6", "logall-lr5e-6", "noreplay-lr5e-6") if n in arms]
    P("| day | control: tok/big pass / pass / served | " + " | ".join(f"{n}: tok/big pass / pass / served" for n in names) + " |")
    P("|---|---|" + "---|" * len(names))
    for c in C:
        row = []
        for n in names:
            dd = arms[n]["days"][c["day"]]
            row.append(f"{dd['spec_stream_code']['tpp_gate1.0']:.2f} / {pct(dd['app_pass'])} / {pct(dd['served_pass'])}")
        P(f"| {c['day']} | {c['stream_tpp']:.2f} / {pct(c['app_pass'])} / {pct(c['served'])} | " + " | ".join(row) + " |")
    P("| mean days 2-6 | " + f"{np.mean([c['stream_tpp'] for c in C[1:]]):.2f} / {pct(np.mean([c['app_pass'] for c in C[1:]]))} / {pct(np.mean([c['served'] for c in C[1:]]))} | "
      + " | ".join(f"{np.mean([arms[n]['days'][d]['spec_stream_code']['tpp_gate1.0'] for d in range(2, 7)]):.2f} / {pct(np.mean([arms[n]['days'][d]['app_pass'] for d in range(2, 7)]))} / {pct(np.mean([arms[n]['days'][d]['served_pass'] for d in range(2, 7)]))}" for n in names) + " |")
json.dump(summ, open(os.path.join(R, "summary.json"), "w"), indent=1)
print("\n".join(out))
