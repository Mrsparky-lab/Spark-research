# Part 7, pilot, draft: the apprentice model (a small model that learns from a big one and calls it less)

**Status: pilot / draft.** These are single-seed, one-session measurements (29 Dec 2026) on one DGX Spark (GB10, 121 GB unified memory). One model pair, 600 coding tasks and 120 chat prompts in the stream, and six simulated "days". "Measured" means it ran here. Numbers marked **model** are arithmetic built on measured numbers. Several day-to-day differences are inside the noise (100 tasks a day gives about ±5 points on a pass rate).

**Idea.** A small *apprentice* answers first. When it is unsure, it defers to a big *master*. Every master answer is logged. In idle "sleep" windows the apprentice is fine-tuned on the log, plus a replay of older log entries. Over time it should handle more on its own and get faster. For exact output from day one, the apprentice can instead *draft* and the master *verify* (speculative decoding). Then every answer is the master's, and the acceptance rate becomes the apprentice's competence score.

This part builds on Part 4 (`recall-on-demand/`). Part 4 found that the 0.5B model agrees with the 14B model on 69% of tokens (80% for code). Its confidence predicts disagreement with AUROC about 0.84. Gated draft-and-check matched big-only quality at about 0.15-0.2 big passes per token.

## Setup

| | |
|---|---|
| apprentice | Qwen2.5-0.5B-Instruct (BF16 for serving; fp32 master weights + BF16 autocast for training) |
| master / teacher | Qwen2.5-14B-Instruct, BF16, greedy, local. **Licence: Apache-2.0**, which allows training other models on its outputs. No outputs from closed-API models were used anywhere. |
| task stream | 6 days x (100 MBPP problems + 20 chat prompts). MBPP is all 974 problems (train/validation/prompt/test pooled and shuffled); 100 are held out and 600 form the stream. Chat prompts are UltraChat-200k `test_sft` first turns. |
| held-out sets (evaluated after every sleep) | 100 MBPP problems; HumanEval (164); 40 UltraChat prompts; 32k tokens of WikiText-103 (forgetting); the day-1 stream tasks (retention) |
| prompts | Chat template. Code: problem + the 3 MBPP asserts + "reply with only the code in one python block". HumanEval: "complete this function" + the prompt. Quality = unit tests run in a sandboxed subprocess (`python -I`, 10 s, 2 GB address-space limit). |
| teacher run | The 14B's greedy answer for every task was generated once, up front (it is deterministic). The day loop then looks up "what the master would have said" for each deferred task. 1,024 answers (127k tokens) took 21 min. |
| gate (task level) | Apprentice confidence = mean over its own answer of (1 - max-prob). Defer if above a threshold, fixed on day 0 so that 50% of held-out MBPP tasks would defer. Day-0 AUROC for predicting a failing answer: 0.71 on the day-1 stream. |
| log | Teacher answers for deferred tasks (code and chat). The "log-all" arm logs every teacher answer, which the speculative mode sees anyway. |
| sleep | Full fine-tune of the 0.5B on the day's log + replay (an equal-sized random sample of all older log entries). AdamW (0.9, 0.95), constant LR, 2 epochs, batch 8 (4 x 2 accumulation), loss on answer tokens only. Each sleep continues from the previous day's weights. |
| speculative competence | Teacher-forced pass of the apprentice over the teacher's own greedy answer. With greedy verification, speculative output equals the teacher's output, so the accepted-run lengths along that path are exact. Reported as **tokens per big pass** for (a) the gated drafter from Part 4 (draft until entropy > 1.0 or 32 drafts) and (b) fixed draft lengths 4 and 8. |

**Arms (all measured, single seed):**

| arm | LR | replay | log | days |
|---|---|---|---|---|
| `main` ("aggressive sleep") | 2e-5 | yes | deferred | 6 |
| `main-lr5e-6` | 5e-6 | yes | deferred | 6 |
| `main-lr1.5e-6` | 1.5e-6 | yes | deferred | 6 |
| `logall-lr5e-6` | 5e-6 | yes | **all** teacher answers | 6 |
| `noreplay-lr5e-6` | 5e-6 | **no** | deferred | 6 |
| control | - | - | - (day-0 apprentice on every day's tasks) | 6 |

Teacher-only pass rates (measured): stream MBPP **77%** (74-81% by day), held-out MBPP **81%**, HumanEval **84%**. Day-0 apprentice: stream 38%, held-out MBPP 35%, HumanEval 35%.

## 1. Main curve, gentle sleep (`main-lr1.5e-6`, measured)

| day | code deferred (fixed gate) | apprentice pass on the day's new tasks | served pass (fixed gate) | teacher-only | tokens / big pass on the day's tasks (gated) | control (no learning): tokens / big pass |
|---|---|---|---|---|---|---|
| 1 | 48% | 37% | 59% | 76% | 6.91 | 6.89 |
| 2 | 33% | 45% | 63% | 78% | 6.86 | 6.73 |
| 3 | 25% | 35% | 51% | 77% | 7.47 | 7.16 |
| 4 | 20% | 42% | 54% | 78% | 7.89 | 7.36 |
| 5 | 17% | 37% | 47% | 81% | 8.15 | 7.39 |
| 6 | 22% | 43% | 49% | 74% | 8.27 | 7.70 |

| after day | held-out MBPP pass | HumanEval pass | held-out code: tokens / big pass (gated / k=4 / k=8) | held-out code token agreement | held-out chat agreement / tokens per pass | WikiText ppl | day-1 tasks pass (retention) |
|---|---|---|---|---|---|---|---|
| 0 | 35% | 35% | 7.04 / 3.96 / 5.84 | 90.8% | 67.2% / 2.17 | 15.81 | (37% before sleep) |
| 1 | 38% | 37% | 7.19 / 4.02 / 6.00 | 91.4% | 67.3% / 2.18 | 15.81 | 38% |
| 2 | 44% | 40% | 7.30 / 4.02 / 5.96 | 91.3% | 67.4% / 2.24 | 15.85 | 41% |
| 3 | 42% | 34% | 7.61 / 4.03 / 6.00 | 91.4% | 67.4% / 2.28 | 15.85 | 45% |
| 4 | 41% | 34% | 7.76 / 4.02 / 5.96 | 91.3% | 67.5% / 2.29 | 15.86 | 47% |
| 5 | 43% | 35% | 7.59 / 4.03 / 5.99 | 91.4% | 67.3% / 2.30 | 15.88 | 48% |
| 6 | 42% | 33% | 7.88 / 4.01 / 5.95 | 91.3% | 67.3% / 2.31 | 15.89 | 50% |

(Full per-arm tables are in `results/tables.md`.)

What this shows:
- **Speculative competence rises slowly and steadily.** On held-out code, tokens per big pass rose 7.04 → 7.88 (+12%). On each day's *new* tasks it rose 6.91 → 8.27, but the no-learning control also rose (6.89 → 7.70) because the task mix changed. The learning effect on new tasks is therefore about **+7% by day 6**. Fixed-length drafting barely moves (k=4: 3.96 → 4.01). The gain is in longer accepted runs, not in per-token agreement (90.8% → 91.3%).
- **Held-out pass rate is suggestive, not proven.** Held-out MBPP went 35% → 41-44% from day 2 on, which is about one standard error per point. HumanEval stayed flat (35% → 33-40%). On the new tasks of each day, the apprentice passed 40% (mean of days 2-6) against the control's 38%, which is noise.
- **No measurable forgetting at this LR.** WikiText ppl 15.81 → 15.89, and chat agreement was flat. Retention of the day-1 tasks it was taught rose 37% → 50%.
- **Deferral fell from 48% to about 20%, but that is not competence.** See section 3: fine-tuning makes the apprentice *more confident* faster than it makes it *more correct*. Served quality with the fixed gate therefore fell (59% → 47-54%), while the control with the same gate stayed at 61-68%.

## 2. Ablations (measured)

Mean over days 2-6 on each day's new tasks, and held-out state after day 6:

| arm | tokens / big pass, new tasks (control 7.27) | apprentice pass, new tasks (control 38%) | served pass, fixed gate (control 64%) | held-out code tokens / big pass, day 0 → 6 | held-out MBPP / HumanEval after day 6 (day 0: 35% / 35%) | WikiText ppl after day 6 (15.81) | held-out chat agreement (67.2%) | day-1 retention after day 6 |
|---|---|---|---|---|---|---|---|---|
| `main` LR 2e-5 | **6.49** (-11%) | **17%** | 34% | 7.04 → **5.41** | **10% / 10%** | **17.46** | 64.3% | 23% |
| `main-lr5e-6` | 7.94 (+9%) | 37% | 44% | 7.04 → 7.96 | 32% / 34% | 16.32 | 66.2% | 56% |
| `main-lr1.5e-6` | 7.73 (+6%) | 40% | 53% | 7.04 → 7.88 | 42% / 33% | 15.89 | 67.3% | 50% |
| `logall-lr5e-6` | **8.34 (+15%)** | 36% | 40% | 7.04 → **8.31** | 38% / 30% | **17.77** | **64.3%** | 66% |
| `noreplay-lr5e-6` | 7.61 (+5%) | 36% | 45% | 7.04 → 7.80 | 27% / 31% | 16.00 | 67.2% | 44% |

- **Learning rate matters most.** Full fine-tuning at 2e-5 on about 50 logged items a night memorises the log: training loss drops 0.74 → 0.19 inside one sleep. It wrecks the apprentice: pass rate 37% → 9-17%, token agreement with the teacher 90.8% → 86.4%, *fewer* tokens per big pass than doing nothing, and WikiText ppl +10%. At 5e-6 and 1.5e-6 the trend is positive. 1.5e-6 was the only setting with essentially zero forgetting.
- **Logging everything** (which speculative mode gives you for free) gave the biggest speed-up (+15% tokens per big pass on new tasks, 8.31 on held-out code). It also caused the most drift: WikiText ppl 15.81 → 17.77, chat agreement 67.2% → 64.3%, and HumanEval 35% → 30%. That is about four times more training tokens per night than the best arm, at a 3x higher LR. A lower LR with log-all was not run.
- **Replay vs none (both at 5e-6):** without replay, tokens per big pass grew less (7.61 vs 7.94 on new tasks) and retention of the day-1 tasks was lower (44% vs 56%). WikiText was slightly *better* without replay (16.00 vs 16.32), because each night trains on fewer tokens. Replay protects what was learned, not general text.
- **Threshold sweep:** done post-hoc on each arm's per-task records rather than as separate runs. The serving threshold does not change what the apprentice learns in the arms below, except through the log. Section 3 has the table. The planned separate 30%/70% gate runs were dropped for time.
- **Rationales ("how would you do this", Hsieh et al. 2023 step-by-step distillation): NOT RUN.** The teacher's explain-then-answer generation (up to 448 tokens per task) ran at about 2.6 tasks/min while sharing the GPU with the apprentice runs. It could not finish inside the session budget, so it was stopped. `teacher.py` and `apprentice.py` contain the code path (multi-task: the answer target plus the rationale target as an extra training item; inference stays answer-only). Answers-only vs answers+rationale is the most obvious next run.

## 3. The confidence gate after sleeping (measured)

At the task level, the gate's AUROC for spotting a failing answer was 0.60-0.81 across all days and arms. The day-0 *threshold*, however, stops meaning anything once the apprentice is fine-tuned. It is trained on confident teacher text, so its max-prob rises everywhere. Deferral collapses: in the lr 5e-6 arm it fell from 48% on day 1 to **3% on day 2**. Served quality then drops to roughly the apprentice's own level.

Re-setting the threshold each morning so that 50% of the *held-out* tasks would defer (unlabelled, cheap) mostly repairs this. `main-lr1.5e-6` example:

| day | fixed day-0 threshold: defer / served | re-calibrated: defer / served | control (no learning, fixed gate): defer / served | teacher-only |
|---|---|---|---|---|
| 1 | 48% / 59% | 48% / 59% | 49% / 60% | 76% |
| 2 | 33% / 63% | 51% / 71% | 46% / 68% | 78% |
| 3 | 25% / 51% | 51% / 62% | 53% / 64% | 77% |
| 4 | 20% / 54% | 35% / 60% | 48% / 64% | 78% |
| 5 | 17% / 47% | 56% / 68% | 55% / 61% | 81% |
| 6 | 22% / 49% | 44% / 61% | 52% / 62% | 74% |

Even re-calibrated, task-level deferral at about 50% gives about 60-70% served quality against 74-81% for the teacher alone. The apprentice simply cannot solve most of the tasks it keeps. After six nights of learning, the re-calibrated served quality is **about the same as the no-learning control** at the same deferral. **Task-level "answer alone when confident" does not reach teacher quality here. Speculative draft-and-check does, by construction.**

## 4. Speed (model)

Tokens per big pass is the speed lever. The serving speed below is **model**, built on Part 4's measured per-pass costs: big 14B BF16 pass 0.133 s when resident, 4.9 s when streamed from an SSD at ~6 GB/s, and apprentice 5 ms per token. It is not a new measurement.

| held-out code, gated drafting | tokens / big pass | tok/s, big resident (big alone ~7.5) | tok/s, big streamed from SSD (naive ~0.2) |
|---|---|---|---|
| day 0 | 7.04 | 41.8 | 1.43 |
| `main-lr1.5e-6` day 6 | 7.88 | 45.6 | 1.60 |
| `logall-lr5e-6` day 6 | 8.31 | 47.5 | 1.69 |
| `main` LR 2e-5 day 6 | 5.41 | 33.7 | 1.10 |

The resident column assumes a verify pass over about 8 tokens costs the same as one decode step (memory-bound). That is optimistic, and Part 4's real free-running HumanEval measurement gave 4.8-6.7 tokens per big pass. Read the relative change, +12-18% after six nights, not the absolute speed. The HumanEval numbers (12.8 tokens per pass) are inflated: in this chat format the teacher re-types the given signature and docstring, which the apprentice copies perfectly.

**"Master on SSD, only spot-checks later" (model):** at 8 tokens per big pass, a 14B BF16 master streamed from SSD gives about 1.6 tok/s. For that to reach interactive speed you need roughly 50+ tokens per pass. Six nights of learning moved it from 7.0 to 7.9-8.3. At this rate the apprentice is nowhere near letting the master live on SSD.

## 5. Compute spent sleeping (measured)

Five arms shared one GPU, so wall times are inflated. A sleep was 10-200 s of wall time: 4k-54k answer tokens (counting both epochs) on a 0.5B. That is tiny next to the teacher (21 min for 1,024 answers). In a real deployment the cost of sleeping is negligible. The cost is the master's time.

## Verdict (honest)

- **The loop works mechanically and the speculative version is safe.** With draft-and-check, every answer is the master's (exact). The apprentice's competence (tokens per big pass) rose about +7-15% over six simulated days beyond the no-learning control. The size depends on how much was logged. That is real but **small**.
- **Getting it wrong is easy and harmful.** Aggressive nightly fine-tuning (full FT at 2e-5 on about 50 items) made the apprentice much worse at everything, including at drafting for its own master. Gentle LR (1.5e-6) was the only setting with no measurable forgetting. Logging everything bought the most speed but the most drift.
- **Falling deferral is a trap.** The confidence gate gets overconfident after every sleep. If you read "it asks the master less" as "it learned", you will be fooled: served quality *dropped* with the fixed gate. Re-calibrate the gate every day, or better, judge competence by speculative acceptance against the master.
- **The apprentice does not become independent at this scale and time.** Its pass rate on new tasks did not clearly improve (40% vs 38% control). A 0.5B model learning from about 300 teacher answers is not going to close a 38% → 77% gap. Over six nights, the apprentice idea pays off as a **better drafter**, not as a replacement.
- Single seed, one model pair, 600 stream tasks, 5 arms in parallel on one GPU. The rationale ablation and separate gate-sweep runs were not done. Treat every number as a first indication.

## Part 7b, follow-up pilot (draft): explain-then-answer, LoRA, and a calibrated gate

**Status: pilot / draft, single seed, measured 29 Dec 2026** on the same Spark, this time **one GPU job at a time** (Part 7 shared the GPU between five arms). Same task stream, held-out sets, model pair and loop as Part 7. The teacher's answers were regenerated from scratch (greedy, BF16; stream MBPP 77.8% vs 77.3% in Part 7, held-out 81%, HumanEval 84%, so tiny numeric differences), together with the explain-then-answer outputs that Part 7 had to drop. The 600 rationales took 27 extra minutes with the GPU to itself (teacher total 50 min). Their pass rate is **73%**, below the answer-only 78%. The no-learning control was re-run against the regenerated answers: tokens per big pass on new tasks, days 2-6, **7.35**; apprentice pass **38%**; served with the fixed 50% gate **64%**. Every arm ran 6 nights with replay and the fixed day-0 gate deciding what gets logged.

`ans-lr1.5e-6` repeats Part 7's best arm. It reproduced it: +8% tokens per big pass vs +6%, WikiText 15.90 vs 15.89, held-out MBPP 44% vs 42% after day 6.

### 7b.1 Explain-then-answer (rationale) distillation vs answer-only (measured)

`rat-*` adds the teacher's explain-then-answer output as a second training item for every logged code task. Serving stays answer-only, so rationales cost nothing at inference.

| arm | tokens / big pass, new tasks d2-6 (control 7.35) | apprentice pass, new tasks d2-6 (control 38%) | held-out MBPP mean d2-6 / after d6 (d0 35%) | HumanEval mean d2-6 / after d6 (d0 35%) | held-out code tokens / big pass d0 → d6 | WikiText ppl d0 → d6 | held-out chat agreement d0 → d6 | answer tokens trained |
|---|---|---|---|---|---|---|---|---|
| `ans-lr1.5e-6` | 7.94 (+8%) | 40% | 43% / 44% | 34% / 31% | 7.00 → 7.69 | 15.81 → 15.90 | 66.9% → 67.2% | 83k |
| `rat-lr1.5e-6` | 8.20 (+12%) | 39% | 37% / 39% | 35% / 33% | 7.00 → 7.66 | 15.81 → 15.93 | 66.9% → 67.0% | 212k |
| `ans-lr5e-6` | 8.09 (+10%) | 34% | 36% / 37% | 30% / 29% | 7.00 → 8.02 | 15.81 → 16.44 | 66.9% → 65.4% | 48k |
| `rat-lr5e-6` | 8.20 (+12%) | 34% | 35% / 37% | 30% / 30% | 7.00 → 7.64 | 15.81 → 16.29 | 66.9% → 65.5% | 145k |

- **No reliable benefit from rationales here.** On each day's new tasks they drafted slightly better (+12% vs +8-10%). On held-out code, tokens per big pass were the same or worse (7.66 vs 7.69; 7.64 vs 8.02), and at lr 1.5e-6 held-out MBPP was *lower* (37% vs 43% mean over days 2-6, about one standard error per point). HumanEval did not move. Forgetting was about the same: WikiText 15.93 vs 15.90 at 1.5e-6, and 16.29 vs 16.44 at 5e-6, which is slightly better.
- Rationales cost 2.5-3x the training tokens and 27 minutes of extra master time. Hsieh et al. (2023) report gains with larger students and task-specific fine-tuning. A 0.5B general apprentice learning from about 300 logged tasks did not show them. Treat this as "not detected", not "disproved".

### 7b.2 LoRA vs full fine-tune (measured)

Answer-only, replay on. LoRA adapters on q/k/v/o/gate/up/down (alpha = 2 x rank, lr 1e-4) are merged into the BF16 serving copy every morning. Only one LoRA learning rate was tried.

| arm | trainable params | tokens / big pass, new tasks d2-6 (control 7.35) | apprentice pass, new tasks d2-6 | held-out MBPP mean d2-6 / after d6 | HumanEval mean d2-6 / after d6 | held-out code tokens / big pass d0 → d6 | WikiText ppl d0 → d6 | held-out chat agreement d0 → d6 | day-1 retention after d6 |
|---|---|---|---|---|---|---|---|---|---|
| full FT, lr 1.5e-6 | 494M | 7.94 (+8%) | 40% | 43% / 44% | 34% / 31% | 7.00 → 7.69 | 15.81 → **15.90** | 66.9% → 67.2% | 48% |
| full FT, lr 5e-6 | 494M | 8.09 (+10%) | 34% | 36% / 37% | 30% / 29% | 7.00 → 8.02 | 15.81 → 16.44 | 66.9% → 65.4% | 52% |
| LoRA r=16, lr 1e-4 | 8.8M | 8.24 (+12%) | 38% | 38% / 39% | 32% / 30% | 7.00 → 7.50 | 15.81 → **16.80** | 66.9% → 65.8% | 55% |
| LoRA r=64, lr 1e-4 | 35.2M | 8.02 (+9%) | **30%** | 31% / 33% | 27% / 32% | 7.00 → 7.74 | 15.81 → **16.97** | 66.9% → 65.0% | 47% |

- **LoRA was not a forgetting shield here.** Both ranks drifted *more* than gentle full fine-tuning: WikiText +6-7% vs +0.6%, and chat agreement fell 1-2 points. r=64 also made the apprentice worse at its job (pass 30% vs control 38%). r=16 drafted as well as any arm on new tasks (+12%) but gained less on held-out code (7.50).
- The usual "LoRA forgets less" result holds at matched, moderate learning rates. The standard LoRA LR (1e-4) on about 50 items a night is too strong. A lower LoRA LR is the obvious next run. Sleep compute was negligible for every arm (37-135 s per six nights on one Spark).

### 7b.3 A calibrated gate: does "asks the master less" track real skill? (measured, post-hoc)

Every arm stored per-task records: confidence at a temperature grid, the share of the master's tokens the apprentice would have drafted, and pass/fail. Five gates were replayed on them. Each morning gate uses only the model that serves that day and the 100 held-out tasks.

- **fixed**: Part 7's day-0 threshold.
- **requantile**: Part 7's fix. Each morning, defer 50% of held-out.
- **temp**: each morning, fit one temperature by minimising the apprentice's NLL on the master's held-out answers, rescale confidence, keep the day-0 threshold.
- **accept** (speculative-acceptance competence): each morning, measure on the master's held-out answers the share of tasks where the apprentice drafts at least A* of the tokens (A* = 91%, the day-0 median). Keep that share of tasks, most confident first.
- **qtarget**: each morning, run the held-out unit tests and pick the loosest threshold at which held-out served quality is within 3 points of the master alone.

Pooled over all 7 arms, days 2+ (32 arm-days):

| gate | mean defer | served pass | teacher-only | served - teacher | pass on kept tasks | tracking: r(keep share, real skill) |
|---|---|---|---|---|---|---|
| fixed (Part 7) | 15% | 44% | 78% | -34 pts | 39% | **-0.37** (keeps more when worse) |
| requantile | 49% | 61% | 78% | -17 pts | 49% | +0.27 |
| temp | 21% | 47% | 78% | -31 pts | 40% | +0.42 |
| accept | 52% | 62% | 78% | -16 pts | 50% | **+0.61** |
| qtarget (3-pt target) | **86%** | **75%** | 78% | **-3 pts** | 63% | +0.57 |

Per arm, days 2-6 mean, qtarget gate (served is 75% in every arm, by construction):

| arm | apprentice skill (pass) | qtarget defer | accept: keep share / served |
|---|---|---|---|
| day-0 model (day 1 of every arm) | 37% | 88% | 50% / 59% |
| `rat-lr1.5e-6` | 39% | **81%** | 50% / 64% |
| `ans-lr1.5e-6` | 40% | 83% | 51% / 65% |
| `ans-lr5e-6` | 34% | 86% | 44% / 61% |
| `lora16-lr1e-4` | 38% | 87% | 48% / 65% |
| `lora64-lr1e-4` | 30% | 88% | 45% / 59% |
| `rat-lr5e-6` | 34% | 89% | 47% / 59% |
| `stress-lr2e-5` (Part 7's destructive LR, 3 nights) | **22%** | **92%** | **31%** / 66% |

- **Temperature scaling detects the overconfidence but does not fix the gate.** The fitted temperature rose from 1.1 to 1.25-1.5 in the arms that drifted, so the NLL fit sees it. Rescaling barely changes the *ranking*, though (AUROC 0.711 raw vs 0.712 scaled), and with a fixed threshold, deferral only went from 15% to 21%. One scalar temperature is the wrong tool. The overconfidence is not uniform.
- **Acceptance-based competence tracks real skill best.** Its keep share follows the apprentice's actual pass rate (r = +0.61). It is the only gate that clearly noticed the stress arm breaking: keep share 50% → 35% → 27%, while the fixed gate kept *more* work (77-83%). This is the signal to use for "should it ask less". It also costs nothing extra in speculative mode, where the master verifies anyway.
- **"Ask less" honestly measured is small.** At a matched quality target (served within 3 points of the master), the best learning arms deferred 81-83% against 88% for the day-0 model. Six nights of learning bought about **5-7 points less deferral**. Deferring only half the tasks costs 15-17 points of quality, the same as the no-learning control (64% served at 50% deferral). The labelled held-out check is cheap (100 unit-test runs a morning) and held the target on average in every arm (75% served vs 76-78% master), including the broken one; single days missed it by up to 6 points.

### 7b verdict (honest)

- **Gentle full fine-tuning (lr 1.5e-6, answers only, replay) is still the best recipe.** It reproduced Part 7: +8% tokens per big pass, held-out MBPP 35% → 44%, essentially no forgetting. Neither change tried here beat it.
- **Explain-then-answer:** no reliable gain for a 0.5B apprentice. It drafted slightly better on new tasks but slightly worse on held-out tasks, at 2.5-3x the training tokens and 27 min of extra master time.
- **LoRA (r=16/64 at lr 1e-4):** more forgetting, not less (WikiText +6-7%), and r=64 hurt the apprentice. LoRA is not automatically safe. The LR matters more than the parameter count.
- **Gate:** a single temperature does not repair overconfidence. Acceptance-against-the-master is the trustworthy competence signal. A gate calibrated each morning against a labelled held-out check keeps served quality within 3 points of the master, but only by sending 81-89% of tasks to it. The best learner saves about 6 points of deferral over the untrained apprentice. The Part 7 conclusion stands: over six nights, the apprentice pays off as a better drafter, not as a replacement.
- Single seed, one model pair, one LoRA LR, 100 tasks a day (±5 points on pass rates). The gate comparison is post-hoc on stored per-task records, and in every arm the fixed gate decided what got logged.

## Code and results

| file | what |
|---|---|
| `code/common.py` | prompts, batched greedy generation (finished rows dropped from the KV cache; prefill token budget per batch), teacher-forced scoring, speculative simulation along the teacher path, sandboxed unit tests |
| `code/teacher.py` | builds the task stream / held-out sets; generates the 14B's answers (and, optionally, explain-then-answer rationales) once; teacher-only pass rates |
| `code/apprentice.py` | one arm: day loop (answer → gate → log → sleep → held-out eval) |
| `code/control.py` | the no-learning control (day-0 apprentice on every day's tasks) |
| `code/analyze.py` | all Part 7 tables in this README → `results/tables.md`, `results/summary.json` |
| `code/analyze_7b.py`, `code/run_7b.sh` | Part 7b: tables (incl. the post-hoc gate replay) → `results/p7b/tables_7b.md`, `summary_7b.json`; run recipe (one GPU job at a time). `apprentice.py` gained `P7_LORA=<rank>` and per-task calibration records; `common.py` records confidence at a temperature grid. |
| `code/guard.sh`, `code/run_all.sh` | safety guard (stops the jobs if memory runs low or another large model server starts) and the run recipe |
| `results/p7b/` | Part 7b per-arm records, the re-run control, teacher reference, full tables |
| `results/` | `arm_*.json` (per day and per task: confidence, pass), `control_day0.json`, `teacher_ref.json` (teacher pass per task), `summary.json`, `tables.md` |

Not included: model weights, datasets, and the teacher's generated answers. All are re-creatable with the code (greedy decoding is deterministic up to BF16 numerics).

**Practical notes from running it.** On GB10, GPU allocations come out of system RAM. A batch-96 prefill of long prompts on the 14B briefly pushed available memory below the 30 GB safety floor. The fix was a per-batch prefill token budget plus loading the weights straight to the GPU. Running the 14B teacher and several training arms at once also crossed the floor, and the guard stopped everything once. Plan memory per process, not per job.
