"""Part 7b analysis: (1) rationale vs answer-only, (2) LoRA vs full fine-tune, (3) gate calibration (post-hoc on
per-task records). usage: analyze_7b.py <results dir with arm_*.json> <part-7 control_day0.json> <out dir>"""
import sys, os, json, glob
import numpy as np

R, CTRL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
TREF = json.load(open(R + "/teacher_ref.json"))
HT = np.array(TREF["held_code_pass"])  # teacher pass per held-out MBPP task
QT = 0.03  # quality target: served within 3 points of teacher-only on the held-out set
A = {}
for f in sorted(glob.glob(R + "/arm_*.json")):
    a = json.load(open(f))
    if a["arm"] != "mini" and len(a["days"]) > 1:
        A[a["arm"]] = a
C = json.load(open(CTRL))
ctrl_tpp = float(np.mean([c["stream_tpp"] for c in C[1:]]))
ctrl_pass = float(np.mean([c["app_pass"] for c in C[1:]]))
L = []
summ = {"arms": {}, "gates": {}}


def p(x, d=0):
    return f"{100 * x:.{d}f}%"


def arm_row(a):
    D = a["days"]; dd = D[2:]  # days 2..N (index = day)
    h0, hN = D[0]["held"], D[-1]["held"]
    r = {"tpp_new": float(np.mean([d["spec_stream_code"]["tpp_gate1.0"] for d in dd])),
         "pass_new": float(np.mean([d["app_pass"] for d in dd])),
         "held_mbpp_mean": float(np.mean([d["held"]["held_code_pass"] for d in D[2:]])),
         "held_he_mean": float(np.mean([d["held"]["he_pass"] for d in D[2:]])),
         "held_mbpp_N": hN["held_code_pass"], "he_N": hN["he_pass"],
         "held_tpp0": h0["spec_held_code"]["tpp_gate1.0"], "held_tppN": hN["spec_held_code"]["tpp_gate1.0"],
         "held_agreeN": hN["spec_held_code"]["agree"],
         "wiki0": h0["wiki_ppl"], "wikiN": hN["wiki_ppl"], "chat0": h0["spec_held_chat"]["agree"],
         "chatN": hN["spec_held_chat"]["agree"], "retN": hN.get("day1_retention_pass"),
         "sleep_tok": int(sum(d["sleep"].get("target_tokens_x_epochs", 0) for d in D[1:])),
         "sleep_s": float(sum(d["sleep"].get("train_s", 0) for d in D[1:])),
         "days": len(D) - 1, "trainable": a.get("trainable_params"), "wall_s": D[-1].get("wall_s")}
    summ["arms"][a["arm"]] = r
    return r


def table(title, names, note=""):
    L.append(f"### {title}\n")
    a0 = next((A[n] for n in names if n in A), None)
    if a0 is None:
        L.append("not run\n"); return
    if note:
        L.append(note + "\n")
    L.append(f"| arm | tokens / big pass, new tasks d2-6 (control {ctrl_tpp:.2f}) | apprentice pass, new tasks d2-6 "
             f"(control {p(ctrl_pass)}) | held-out MBPP: mean d2-6 / after last day (d0 {p(a0['days'][0]['held']['held_code_pass'])}) "
             f"| HumanEval: mean d2-6 / after last day (d0 {p(a0['days'][0]['held']['he_pass'])}) | held-out code tokens / big pass d0 -> last "
             f"| WikiText ppl d0 -> last | held-out chat agreement d0 -> last | day-1 retention after last day | answer tokens trained (all nights, x epochs) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        if n not in A:
            L.append(f"| `{n}` | not run | | | | | | | | |"); continue
        r = arm_row(A[n])
        L.append(f"| `{n}` | {r['tpp_new']:.2f} ({100 * (r['tpp_new'] / ctrl_tpp - 1):+.0f}%) | {p(r['pass_new'])} | "
                 f"{p(r['held_mbpp_mean'])} / {p(r['held_mbpp_N'])} | {p(r['held_he_mean'])} / {p(r['he_N'])} | "
                 f"{r['held_tpp0']:.2f} -> {r['held_tppN']:.2f} | {r['wiki0']:.2f} -> {r['wikiN']:.2f} | "
                 f"{p(r['chat0'], 1)} -> {p(r['chatN'], 1)} | {p(r['retN']) if r['retN'] is not None else '-'} | {r['sleep_tok']:,} |")
    L.append("")


def per_day(names, title):
    L.append(f"#### {title}: per day (held-out MBPP / tokens per big pass on the day's new tasks)\n")
    L.append("| arm | " + " | ".join(f"d{d}" for d in range(7)) + " |")
    L.append("|---|" + "---|" * 7)
    for n in names:
        if n not in A:
            continue
        D = A[n]["days"]
        cells = []
        for d in range(7):
            if d >= len(D):
                cells.append("-"); continue
            t = D[d].get("spec_stream_code", {}).get("tpp_gate1.0")
            cells.append(f"{p(D[d]['held']['held_code_pass'])} / {t:.2f}" if t else p(D[d]['held']['held_code_pass']))
        L.append(f"| `{n}` | " + " | ".join(cells) + " |")
    L.append("")


# ---------------- (1) and (2)
table("(1) Explain-then-answer (rationale) distillation vs answer-only",
      ["ans-lr1.5e-6", "rat-lr1.5e-6", "ans-lr5e-6", "rat-lr5e-6"],
      "Full fine-tune, replay on, fixed day-0 gate (50%), 6 nights. `rat-*` adds the teacher's explain-then-answer "
      "output as a second training item for every logged code task; serving stays answer-only.")
per_day(["ans-lr1.5e-6", "rat-lr1.5e-6", "ans-lr5e-6", "rat-lr5e-6"], "(1)")
table("(2) LoRA vs full fine-tune", ["ans-lr1.5e-6", "ans-lr5e-6", "lora16-lr1e-4", "lora64-lr1e-4"],
      "Answer-only, replay on. LoRA on q/k/v/o/gate/up/down, alpha = 2 x rank, lr 1e-4, merged into the BF16 "
      "serving copy every morning.")
per_day(["ans-lr1.5e-6", "ans-lr5e-6", "lora16-lr1e-4", "lora64-lr1e-4"], "(2)")
L.append("| arm | trainable params | sleep wall time, all nights (s) | arm wall time (s) |\n|---|---|---|---|")
for n in ["ans-lr1.5e-6", "ans-lr5e-6", "lora16-lr1e-4", "lora64-lr1e-4", "rat-lr1.5e-6", "rat-lr5e-6"]:
    if n in A:
        r = summ["arms"][n]
        L.append(f"| `{n}` | {r['trainable']:,} | {r['sleep_s']:.0f} | {r['wall_s']:.0f} |")
L.append("")
if "stress-lr2e-5" in A:
    table("Stress arm (for the gate test)", ["stress-lr2e-5"], "Part 7's destructive setting (full FT, lr 2e-5), 3 nights.")

# ---------------- (3) gate calibration
temps = next(iter(A.values()))["temps"]


def auroc(score, bad):
    s, b = np.array(score), np.array(bad, bool)
    if b.all() or (~b).all():
        return float("nan")
    r = s.argsort().argsort() + 1
    return float((r[b].sum() - b.sum() * (b.sum() + 1) / 2) / (b.sum() * (~b).sum()))


def gates(a):
    D = a["days"]; h0 = D[0]["held"]
    t0 = int(np.argmin(h0["held_code_nllT"]))
    raw0 = np.array(h0["held_code_conf"])
    thr_raw = float(np.quantile(raw0, 0.5))
    thr_T = float(np.quantile([c[t0] for c in h0["held_code_confT"]], 0.5))
    A_star = float(np.median(h0["held_code_accept"]))
    out = []
    for d in range(1, len(D)):
        day, hm = D[d], D[d - 1]["held"]  # the morning check uses the model that serves day d (= after night d-1)
        cc, ok, tp = np.array(day["code_conf"]), np.array(day["app_ok"]), np.array(day["teacher_ok"])
        cT = np.array(day["code_confT"]); acc = np.array(day["code_accept"])
        td = int(np.argmin(hm["held_code_nllT"]))
        k_d = float(np.mean(np.array(hm["held_code_accept"]) >= A_star))  # competence: share of held-out tasks drafted >= A*
        hc, hok = np.array(hm["held_code_conf"]), np.array(hm["held_code_ok"])
        best = -1.0  # quality-target gate: loosest threshold whose held-out served pass >= teacher - QT
        for t in sorted(set(hc.tolist()) | {-1.0}):
            if np.where(hc > t, HT, hok).mean() >= HT.mean() - QT:
                best = t
        g = {"fixed": cc > thr_raw, "qtarget": cc > best,
             "requantile": cc > float(np.quantile(hm["held_code_conf"], 0.5)),
             "temp": cT[:, td] > thr_T,
             "accept": cc > float(np.quantile(hm["held_code_conf"], min(max(k_d, 0.0), 1.0))) if k_d > 0 else np.ones(len(cc), bool),
             "oracle-rate": None}
        o = {"day": d, "app_pass": float(ok.mean()), "teacher": float(tp.mean()), "T": temps[td], "k_accept": k_d,
             "auroc_raw": auroc(cc, ~ok), "auroc_T": auroc(cT[:, td], ~ok), "mean_accept": float(acc.mean())}
        for name, df in g.items():
            if df is None:
                continue
            served = np.where(df, tp, ok)
            kept = ~df
            o[name] = {"defer": float(df.mean()), "served": float(served.mean()),
                       "pass_kept": float(ok[kept].mean()) if kept.any() else None}
        out.append(o)
    return {"T0": temps[t0], "A_star": A_star, "days": out}


G = {n: gates(a) for n, a in A.items()}
summ["gates"] = G
GN = ["fixed", "requantile", "temp", "accept", "qtarget"]
L.append("### (3) Gate calibration (post-hoc on per-task records; the in-run log used the fixed gate)\n")
L.append("Gates: **fixed** = Part 7's day-0 threshold on raw confidence (50% of held-out deferred on day 0). "
         "**requantile** = Part 7's fix, re-set the threshold each morning so 50% of held-out tasks defer. "
         "**temp** = each morning fit one temperature T by minimising the apprentice's NLL on the master's 100 held-out "
         "answers (grid " + ", ".join(str(t) for t in temps) + "), score confidence at T, keep the day-0 threshold. "
         "**accept** = competence from speculative acceptance: each morning measure, on the 100 held-out master answers, "
         "the share of tasks where the apprentice would have drafted >= A* of the master's tokens (A* = day-0 median); "
         "keep that share of tasks (least-uncertain first), defer the rest. "
         "**qtarget** = quality-target gate: each morning run the held-out MBPP unit tests (labelled, 100 tasks) and pick the "
         "loosest confidence threshold at which held-out served quality is within 3 points of the master alone.\n")
for n in A:
    g = G[n]
    L.append(f"#### `{n}` (day-0 fit T = {g['T0']}, A* = {p(g['A_star'], 1)})\n")
    L.append("| day | apprentice pass (skill) | teacher-only | fitted T | accept-competence keep share | " +
             " | ".join(f"{x}: defer / served / pass on kept" for x in GN) + " |")
    L.append("|---|---|---|---|---|" + "---|" * len(GN))
    for o in g["days"]:
        L.append(f"| {o['day']} | {p(o['app_pass'])} | {p(o['teacher'])} | {o['T']} | {p(o['k_accept'])} | " +
                 " | ".join(f"{p(o[x]['defer'])} / {p(o[x]['served'])} / {p(o[x]['pass_kept']) if o[x]['pass_kept'] is not None else '-'}" for x in GN) + " |")
    L.append("")

# pooled summary over all arms, days >= 2
L.append("#### (3) Pooled over all arms, days 2+ \n")
L.append("Tracking = Pearson correlation, across (arm, day) cells, between the share of tasks the apprentice keeps and its "
         "real pass rate on that day's tasks. Good calibration: keeps more when it is better, so pass-on-kept stays flat.\n")
L.append("| gate | mean defer | mean served pass | mean teacher-only | served - teacher (pts) | mean pass on kept (spread across cells) | tracking r(keep share, skill) |")
L.append("|---|---|---|---|---|---|---|")
for x in GN:
    cells = [o for n in A for o in G[n]["days"] if o["day"] >= 2]
    keep = np.array([1 - o[x]["defer"] for o in cells]); skill = np.array([o["app_pass"] for o in cells])
    pk = [o[x]["pass_kept"] for o in cells if o[x]["pass_kept"] is not None]
    r = float(np.corrcoef(keep, skill)[0, 1]) if keep.std() > 0 else float("nan")
    sv = float(np.mean([o[x]["served"] for o in cells])); te = float(np.mean([o["teacher"] for o in cells]))
    L.append(f"| {x} | {p(np.mean([o[x]['defer'] for o in cells]))} | {p(sv)} | {p(te)} | {100 * (sv - te):+.1f} | "
             f"{p(np.mean(pk))} ({p(np.min(pk))}-{p(np.max(pk))}) | {r:+.2f} |")
    summ.setdefault("pooled", {})[x] = {"defer": float(np.mean([o[x]['defer'] for o in cells])), "served": sv,
                                        "teacher": te, "r_keep_skill": r, "pass_kept_mean": float(np.mean(pk))}
L.append("")
# AUROC raw vs temp (ranking quality)
ar = [o["auroc_raw"] for n in A for o in G[n]["days"]]; at = [o["auroc_T"] for n in A for o in G[n]["days"]]
L.append(f"Ranking quality (AUROC for spotting a failing answer, mean over all arm-days): raw {np.nanmean(ar):.3f}, "
         f"temperature-scaled {np.nanmean(at):.3f}.\n")
# quality-target sweep: served quality vs big-only and big calls, accept gate vs requantile, all arm-days pooled
os.makedirs(OUT, exist_ok=True)
open(OUT + "/tables_7b.md", "w").write("\n".join(L) + "\n")
json.dump(summ, open(OUT + "/summary_7b.json", "w"), indent=1)
print("\n".join(L))
