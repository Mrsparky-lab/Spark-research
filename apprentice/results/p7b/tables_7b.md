### (1) Explain-then-answer (rationale) distillation vs answer-only

Full fine-tune, replay on, fixed day-0 gate (50%), 6 nights. `rat-*` adds the teacher's explain-then-answer output as a second training item for every logged code task; serving stays answer-only.

| arm | tokens / big pass, new tasks d2-6 (control 7.35) | apprentice pass, new tasks d2-6 (control 38%) | held-out MBPP: mean d2-6 / after last day (d0 35%) | HumanEval: mean d2-6 / after last day (d0 35%) | held-out code tokens / big pass d0 -> last | WikiText ppl d0 -> last | held-out chat agreement d0 -> last | day-1 retention after last day | answer tokens trained (all nights, x epochs) |
|---|---|---|---|---|---|---|---|---|---|
| `ans-lr1.5e-6` | 7.94 (+8%) | 40% | 43% / 44% | 34% / 31% | 7.00 -> 7.69 | 15.81 -> 15.90 | 66.9% -> 67.2% | 48% | 83,238 |
| `rat-lr1.5e-6` | 8.20 (+12%) | 39% | 37% / 39% | 35% / 33% | 7.00 -> 7.66 | 15.81 -> 15.93 | 66.9% -> 67.0% | 52% | 211,882 |
| `ans-lr5e-6` | 8.09 (+10%) | 34% | 36% / 37% | 30% / 29% | 7.00 -> 8.02 | 15.81 -> 16.44 | 66.9% -> 65.4% | 52% | 48,138 |
| `rat-lr5e-6` | 8.20 (+12%) | 34% | 35% / 37% | 30% / 30% | 7.00 -> 7.64 | 15.81 -> 16.29 | 66.9% -> 65.5% | 52% | 145,108 |

#### (1): per day (held-out MBPP / tokens per big pass on the day's new tasks)

| arm | d0 | d1 | d2 | d3 | d4 | d5 | d6 |
|---|---|---|---|---|---|---|---|
| `ans-lr1.5e-6` | 35% | 38% / 6.71 | 41% / 6.95 | 44% / 7.65 | 43% / 8.21 | 42% / 8.34 | 44% / 8.57 |
| `rat-lr1.5e-6` | 35% | 38% / 6.71 | 39% / 6.98 | 40% / 7.90 | 34% / 8.49 | 35% / 8.67 | 39% / 8.96 |
| `ans-lr5e-6` | 35% | 34% / 6.71 | 35% / 7.35 | 35% / 8.00 | 35% / 8.44 | 37% / 8.36 | 37% / 8.30 |
| `rat-lr5e-6` | 35% | 31% / 6.71 | 37% / 7.67 | 33% / 7.87 | 33% / 8.68 | 34% / 8.43 | 37% / 8.38 |

### (2) LoRA vs full fine-tune

Answer-only, replay on. LoRA on q/k/v/o/gate/up/down, alpha = 2 x rank, lr 1e-4, merged into the BF16 serving copy every morning.

| arm | tokens / big pass, new tasks d2-6 (control 7.35) | apprentice pass, new tasks d2-6 (control 38%) | held-out MBPP: mean d2-6 / after last day (d0 35%) | HumanEval: mean d2-6 / after last day (d0 35%) | held-out code tokens / big pass d0 -> last | WikiText ppl d0 -> last | held-out chat agreement d0 -> last | day-1 retention after last day | answer tokens trained (all nights, x epochs) |
|---|---|---|---|---|---|---|---|---|---|
| `ans-lr1.5e-6` | 7.94 (+8%) | 40% | 43% / 44% | 34% / 31% | 7.00 -> 7.69 | 15.81 -> 15.90 | 66.9% -> 67.2% | 48% | 83,238 |
| `ans-lr5e-6` | 8.09 (+10%) | 34% | 36% / 37% | 30% / 29% | 7.00 -> 8.02 | 15.81 -> 16.44 | 66.9% -> 65.4% | 52% | 48,138 |
| `lora16-lr1e-4` | 8.24 (+12%) | 38% | 38% / 39% | 32% / 30% | 7.00 -> 7.50 | 15.81 -> 16.80 | 66.9% -> 65.8% | 55% | 59,204 |
| `lora64-lr1e-4` | 8.02 (+9%) | 30% | 31% / 33% | 27% / 32% | 7.00 -> 7.74 | 15.81 -> 16.97 | 66.9% -> 65.0% | 47% | 45,904 |

#### (2): per day (held-out MBPP / tokens per big pass on the day's new tasks)

| arm | d0 | d1 | d2 | d3 | d4 | d5 | d6 |
|---|---|---|---|---|---|---|---|
| `ans-lr1.5e-6` | 35% | 38% / 6.71 | 41% / 6.95 | 44% / 7.65 | 43% / 8.21 | 42% / 8.34 | 44% / 8.57 |
| `ans-lr5e-6` | 35% | 34% / 6.71 | 35% / 7.35 | 35% / 8.00 | 35% / 8.44 | 37% / 8.36 | 37% / 8.30 |
| `lora16-lr1e-4` | 35% | 35% / 6.71 | 32% / 7.34 | 42% / 8.15 | 40% / 8.27 | 35% / 8.67 | 39% / 8.77 |
| `lora64-lr1e-4` | 35% | 24% / 6.71 | 26% / 7.54 | 35% / 8.08 | 30% / 7.98 | 33% / 8.50 | 33% / 7.98 |

| arm | trainable params | sleep wall time, all nights (s) | arm wall time (s) |
|---|---|---|---|
| `ans-lr1.5e-6` | 494,032,768 | 72 | 939 |
| `ans-lr5e-6` | 494,032,768 | 52 | 911 |
| `lora16-lr1e-4` | 8,798,208 | 50 | 894 |
| `lora64-lr1e-4` | 35,192,832 | 37 | 905 |
| `rat-lr1.5e-6` | 494,032,768 | 135 | 984 |
| `rat-lr5e-6` | 494,032,768 | 97 | 902 |

### Stress arm (for the gate test)

Part 7's destructive setting (full FT, lr 2e-5), 3 nights.

| arm | tokens / big pass, new tasks d2-6 (control 7.35) | apprentice pass, new tasks d2-6 (control 38%) | held-out MBPP: mean d2-6 / after last day (d0 35%) | HumanEval: mean d2-6 / after last day (d0 35%) | held-out code tokens / big pass d0 -> last | WikiText ppl d0 -> last | held-out chat agreement d0 -> last | day-1 retention after last day | answer tokens trained (all nights, x epochs) |
|---|---|---|---|---|---|---|---|---|---|
| `stress-lr2e-5` | 6.55 (-11%) | 22% | 17% / 19% | 13% / 11% | 7.00 -> 5.55 | 15.81 -> 16.79 | 66.9% -> 63.9% | 25% | 25,302 |

### (3) Gate calibration (post-hoc on per-task records; the in-run log used the fixed gate)

Gates: **fixed** = Part 7's day-0 threshold on raw confidence (50% of held-out deferred on day 0). **requantile** = Part 7's fix, re-set the threshold each morning so 50% of held-out tasks defer. **temp** = each morning fit one temperature T by minimising the apprentice's NLL on the master's 100 held-out answers (grid 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0), score confidence at T, keep the day-0 threshold. **accept** = competence from speculative acceptance: each morning measure, on the 100 held-out master answers, the share of tasks where the apprentice would have drafted >= A* of the master's tokens (A* = day-0 median); keep that share of tasks (least-uncertain first), defer the rest. **qtarget** = quality-target gate: each morning run the held-out MBPP unit tests (labelled, 100 tasks) and pick the loosest confidence threshold at which held-out served quality is within 3 points of the master alone.

#### `ans-lr1.5e-6` (day-0 fit T = 1.1, A* = 91.0%)

| day | apprentice pass (skill) | teacher-only | fitted T | accept-competence keep share | fixed: defer / served / pass on kept | requantile: defer / served / pass on kept | temp: defer / served / pass on kept | accept: defer / served / pass on kept | qtarget: defer / served / pass on kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37% | 76% | 1.1 | 50% | 48% / 59% / 52% | 48% / 59% / 52% | 49% / 61% / 55% | 48% / 59% / 52% | 88% / 70% / 42% |
| 2 | 46% | 79% | 1.0 | 52% | 34% / 67% / 62% | 50% / 74% / 72% | 17% / 57% / 53% | 50% / 74% / 72% | 81% / 78% / 84% |
| 3 | 37% | 74% | 1.1 | 51% | 29% / 53% / 45% | 54% / 61% / 52% | 29% / 53% / 45% | 53% / 61% / 53% | 88% / 70% / 50% |
| 4 | 43% | 78% | 1.1 | 47% | 11% / 49% / 47% | 40% / 61% / 58% | 11% / 49% / 47% | 43% / 63% / 60% | 88% / 75% / 67% |
| 5 | 34% | 84% | 1.1 | 51% | 17% / 46% / 41% | 53% / 64% / 45% | 17% / 46% / 41% | 53% / 64% / 45% | 84% / 79% / 69% |
| 6 | 40% | 76% | 1.1 | 55% | 17% / 46% / 45% | 51% / 64% / 59% | 18% / 46% / 45% | 48% / 62% / 58% | 74% / 71% / 69% |

#### `ans-lr5e-6` (day-0 fit T = 1.1, A* = 91.0%)

| day | apprentice pass (skill) | teacher-only | fitted T | accept-competence keep share | fixed: defer / served / pass on kept | requantile: defer / served / pass on kept | temp: defer / served / pass on kept | accept: defer / served / pass on kept | qtarget: defer / served / pass on kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37% | 76% | 1.1 | 50% | 48% / 59% / 52% | 48% / 59% / 52% | 49% / 61% / 55% | 48% / 59% / 52% | 88% / 70% / 42% |
| 2 | 41% | 79% | 1.1 | 44% | 19% / 53% / 46% | 54% / 68% / 57% | 17% / 52% / 46% | 59% / 70% / 59% | 88% / 76% / 58% |
| 3 | 28% | 74% | 1.5 | 37% | 8% / 32% / 29% | 53% / 55% / 36% | 35% / 45% / 32% | 65% / 61% / 40% | 91% / 71% / 67% |
| 4 | 36% | 78% | 1.25 | 46% | 11% / 46% / 40% | 41% / 59% / 47% | 17% / 49% / 42% | 42% / 59% / 47% | 79% / 75% / 76% |
| 5 | 29% | 84% | 1.25 | 50% | 10% / 34% / 30% | 46% / 56% / 33% | 21% / 42% / 33% | 46% / 56% / 33% | 90% / 80% / 60% |
| 6 | 36% | 76% | 1.25 | 43% | 12% / 43% / 41% | 44% / 61% / 55% | 14% / 45% / 42% | 51% / 61% / 53% | 81% / 73% / 63% |

#### `lora16-lr1e-4` (day-0 fit T = 1.1, A* = 91.0%)

| day | apprentice pass (skill) | teacher-only | fitted T | accept-competence keep share | fixed: defer / served / pass on kept | requantile: defer / served / pass on kept | temp: defer / served / pass on kept | accept: defer / served / pass on kept | qtarget: defer / served / pass on kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37% | 76% | 1.1 | 50% | 48% / 59% / 52% | 48% / 59% / 52% | 49% / 61% / 55% | 48% / 59% / 52% | 88% / 70% / 42% |
| 2 | 43% | 79% | 1.1 | 48% | 16% / 53% / 48% | 58% / 73% / 71% | 16% / 53% / 48% | 59% / 73% / 71% | 88% / 79% / 83% |
| 3 | 27% | 74% | 1.25 | 43% | 13% / 37% / 30% | 53% / 54% / 38% | 23% / 42% / 31% | 57% / 54% / 33% | 91% / 73% / 78% |
| 4 | 42% | 78% | 1.25 | 49% | 19% / 53% / 51% | 44% / 63% / 59% | 26% / 57% / 51% | 44% / 63% / 59% | 76% / 72% / 71% |
| 5 | 33% | 84% | 1.25 | 52% | 10% / 40% / 36% | 58% / 71% / 60% | 15% / 43% / 38% | 54% / 70% / 59% | 88% / 80% / 58% |
| 6 | 43% | 76% | 1.25 | 49% | 10% / 46% / 47% | 52% / 63% / 56% | 19% / 46% / 46% | 52% / 63% / 56% | 90% / 73% / 70% |

#### `lora64-lr1e-4` (day-0 fit T = 1.1, A* = 91.0%)

| day | apprentice pass (skill) | teacher-only | fitted T | accept-competence keep share | fixed: defer / served / pass on kept | requantile: defer / served / pass on kept | temp: defer / served / pass on kept | accept: defer / served / pass on kept | qtarget: defer / served / pass on kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37% | 76% | 1.1 | 50% | 48% / 59% / 52% | 48% / 59% / 52% | 49% / 61% / 55% | 48% / 59% / 52% | 88% / 70% / 42% |
| 2 | 33% | 79% | 1.5 | 44% | 9% / 39% / 36% | 57% / 67% / 49% | 47% / 61% / 40% | 60% / 68% / 52% | 91% / 76% / 44% |
| 3 | 28% | 74% | 1.5 | 46% | 9% / 30% / 29% | 46% / 50% / 31% | 34% / 43% / 27% | 48% / 51% / 33% | 95% / 73% / 80% |
| 4 | 34% | 78% | 1.25 | 47% | 19% / 46% / 40% | 49% / 59% / 51% | 29% / 52% / 42% | 50% / 60% / 52% | 84% / 74% / 69% |
| 5 | 24% | 84% | 1.25 | 47% | 5% / 28% / 25% | 55% / 62% / 36% | 15% / 33% / 27% | 59% / 64% / 34% | 83% / 79% / 53% |
| 6 | 30% | 76% | 1.1 | 40% | 14% / 39% / 33% | 43% / 50% / 35% | 14% / 39% / 33% | 50% / 54% / 36% | 89% / 72% / 36% |

#### `rat-lr1.5e-6` (day-0 fit T = 1.1, A* = 91.0%)

| day | apprentice pass (skill) | teacher-only | fitted T | accept-competence keep share | fixed: defer / served / pass on kept | requantile: defer / served / pass on kept | temp: defer / served / pass on kept | accept: defer / served / pass on kept | qtarget: defer / served / pass on kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37% | 76% | 1.1 | 50% | 48% / 59% / 52% | 48% / 59% / 52% | 49% / 61% / 55% | 48% / 59% / 52% | 88% / 70% / 42% |
| 2 | 45% | 79% | 1.0 | 53% | 36% / 66% / 59% | 52% / 72% / 65% | 20% / 57% / 52% | 49% / 72% / 65% | 85% / 79% / 87% |
| 3 | 38% | 74% | 1.1 | 51% | 16% / 49% / 44% | 47% / 59% / 53% | 16% / 49% / 44% | 47% / 59% / 53% | 82% / 70% / 56% |
| 4 | 43% | 78% | 1.1 | 48% | 18% / 54% / 50% | 44% / 66% / 62% | 17% / 54% / 49% | 45% / 66% / 64% | 75% / 76% / 84% |
| 5 | 28% | 84% | 1.25 | 50% | 9% / 35% / 31% | 55% / 63% / 44% | 19% / 40% / 33% | 55% / 63% / 44% | 86% / 80% / 64% |
| 6 | 43% | 76% | 1.25 | 49% | 7% / 47% / 44% | 35% / 62% / 58% | 17% / 53% / 49% | 35% / 62% / 58% | 77% / 70% / 57% |

#### `rat-lr5e-6` (day-0 fit T = 1.1, A* = 91.0%)

| day | apprentice pass (skill) | teacher-only | fitted T | accept-competence keep share | fixed: defer / served / pass on kept | requantile: defer / served / pass on kept | temp: defer / served / pass on kept | accept: defer / served / pass on kept | qtarget: defer / served / pass on kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37% | 76% | 1.1 | 50% | 48% / 59% / 52% | 48% / 59% / 52% | 49% / 61% / 55% | 48% / 59% / 52% | 88% / 70% / 42% |
| 2 | 39% | 79% | 1.25 | 52% | 8% / 45% / 40% | 40% / 64% / 60% | 16% / 53% / 44% | 39% / 64% / 59% | 85% / 78% / 93% |
| 3 | 26% | 74% | 1.25 | 47% | 12% / 33% / 30% | 51% / 50% / 35% | 21% / 36% / 28% | 57% / 52% / 33% | 95% / 72% / 20% |
| 4 | 39% | 78% | 1.25 | 48% | 10% / 43% / 43% | 44% / 61% / 46% | 19% / 49% / 46% | 45% / 61% / 47% | 90% / 76% / 80% |
| 5 | 28% | 84% | 1.25 | 47% | 12% / 33% / 30% | 46% / 57% / 37% | 19% / 39% / 31% | 51% / 60% / 39% | 89% / 80% / 27% |
| 6 | 37% | 76% | 1.25 | 40% | 15% / 44% / 39% | 44% / 55% / 46% | 19% / 46% / 41% | 54% / 56% / 48% | 87% / 71% / 54% |

#### `stress-lr2e-5` (day-0 fit T = 1.1, A* = 91.0%)

| day | apprentice pass (skill) | teacher-only | fitted T | accept-competence keep share | fixed: defer / served / pass on kept | requantile: defer / served / pass on kept | temp: defer / served / pass on kept | accept: defer / served / pass on kept | qtarget: defer / served / pass on kept |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37% | 76% | 1.1 | 50% | 48% / 59% / 52% | 48% / 59% / 52% | 49% / 61% / 55% | 48% / 59% / 52% | 88% / 70% / 42% |
| 2 | 25% | 79% | 1.25 | 35% | 23% / 42% / 31% | 48% / 59% / 37% | 34% / 48% / 33% | 67% / 70% / 48% | 91% / 78% / 56% |
| 3 | 20% | 74% | 1.25 | 27% | 17% / 32% / 24% | 53% / 49% / 30% | 33% / 37% / 27% | 75% / 62% / 36% | 94% / 72% / 33% |

#### (3) Pooled over all arms, days 2+ 

Tracking = Pearson correlation, across (arm, day) cells, between the share of tasks the apprentice keeps and its real pass rate on that day's tasks. Good calibration: keeps more when it is better, so pass-on-kept stays flat.

| gate | mean defer | mean served pass | mean teacher-only | served - teacher (pts) | mean pass on kept (spread across cells) | tracking r(keep share, skill) |
|---|---|---|---|---|---|---|
| fixed | 15% | 44% | 78% | -34.3 | 39% (24%-62%) | -0.37 |
| requantile | 49% | 61% | 78% | -17.1 | 49% (30%-72%) | +0.27 |
| temp | 21% | 47% | 78% | -30.8 | 40% (27%-53%) | +0.42 |
| accept | 52% | 62% | 78% | -15.7 | 50% (33%-72%) | +0.61 |
| qtarget | 86% | 75% | 78% | -3.1 | 63% (20%-93%) | +0.57 |

Ranking quality (AUROC for spotting a failing answer, mean over all arm-days): raw 0.711, temperature-scaled 0.712.

