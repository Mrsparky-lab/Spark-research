## Teacher reference (measured)
teacher-only pass: stream MBPP 77%, held-out MBPP 81%, HumanEval 84%

## arm `logall-lr5e-6` (gate 0.5, rationale 0, replay 1, log-all 1, lr 5e-06); days done 6
thresholds: code mean(1-maxprob) > 0.108, chat > 0.342

| day | code deferred | chat deferred | apprentice pass (today's tasks, before sleep) | served pass | teacher-only pass | gate AUROC | stream code: agree / tokens per big pass (gated) | stream chat: agree / tok per pass | sleep items / s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% | 25% | 37% | 59% | 76% | 0.71 | 91% / 6.9 | 66% / 2.1 | 120 / 115 |
| 2 | 14% | 35% | 40% | 50% | 78% | 0.78 | 91% / 7.6 | 67% / 2.3 | 240 / 194 |
| 3 | 10% | 0% | 33% | 40% | 77% | 0.67 | 91% / 8.3 | 68% / 2.6 | 240 / 163 |
| 4 | 6% | 0% | 35% | 40% | 78% | 0.69 | 91% / 8.5 | 62% / 2.3 | 240 / 158 |
| 5 | 3% | 0% | 33% | 35% | 81% | 0.68 | 91% / 8.6 | 68% / 2.7 | 240 / 169 |
| 6 | 0% | 0% | 37% | 37% | 74% | 0.64 | 91% / 8.8 | 67% / 2.6 | 240 / 86 |

| after day | held-out MBPP pass | HumanEval pass | held-out code agree / tpp k4 / k8 / gated | HumanEval agree / tpp gated | held-out chat agree / tpp gated / NLL | WikiText ppl | day-1 tasks pass (retention) |
|---|---|---|---|---|---|---|---|
| 0 | 35% | 35% | 91% / 3.96 / 5.84 / 7.04 | 96% / 12.77 | 67% / 2.17 / 1.221 | 15.81 | - |
| 1 | 36% | 33% | 91% / 3.94 / 5.79 / 7.65 | 96% / 13.33 | 67% / 2.33 / 1.251 | 16.10 | 63% |
| 2 | 40% | 28% | 91% / 3.96 / 5.85 / 8.10 | 96% / 13.77 | 65% / 2.41 / 1.428 | 16.69 | 76% |
| 3 | 37% | 27% | 91% / 3.96 / 5.82 / 8.22 | 96% / 13.91 | 65% / 2.43 / 1.605 | 16.84 | 73% |
| 4 | 36% | 32% | 90% / 3.93 / 5.72 / 7.93 | 95% / 13.54 | 65% / 2.43 / 1.498 | 17.19 | 66% |
| 5 | 37% | 29% | 91% / 3.99 / 5.80 / 8.33 | 95% / 13.55 | 65% / 2.40 / 1.540 | 17.39 | 67% |
| 6 | 38% | 30% | 91% / 3.98 / 5.83 / 8.31 | 95% / 13.40 | 64% / 2.41 / 1.603 | 17.77 | 66% |

Modelled speed (**model**; big pass 0.133 s resident / 4.9 s SSD-streamed, small 5 ms/token, both quoted from Part 4) on held-out code, gated speculative:
| after day | tokens / big pass | tok/s big resident (big-only 7.5) | tok/s big on SSD (naive 0.2) |
|---|---|---|---|
| 0 | 7.04 | 41.8 | 1.43 |
| 1 | 7.65 | 44.6 | 1.55 |
| 2 | 8.10 | 46.6 | 1.64 |
| 3 | 8.22 | 47.1 | 1.66 |
| 4 | 7.93 | 45.8 | 1.60 |
| 5 | 8.33 | 47.6 | 1.68 |
| 6 | 8.31 | 47.5 | 1.68 |

## arm `main-lr1.5e-6` (gate 0.5, rationale 0, replay 1, log-all 0, lr 1.5e-06); days done 6
thresholds: code mean(1-maxprob) > 0.108, chat > 0.342

| day | code deferred | chat deferred | apprentice pass (today's tasks, before sleep) | served pass | teacher-only pass | gate AUROC | stream code: agree / tokens per big pass (gated) | stream chat: agree / tok per pass | sleep items / s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% | 25% | 37% | 59% | 76% | 0.71 | 91% / 6.9 | 66% / 2.1 | 53 / 53 |
| 2 | 33% | 70% | 45% | 63% | 78% | 0.81 | 91% / 6.9 | 67% / 2.2 | 94 / 83 |
| 3 | 25% | 30% | 35% | 51% | 77% | 0.68 | 92% / 7.5 | 70% / 2.4 | 62 / 36 |
| 4 | 20% | 30% | 42% | 54% | 78% | 0.76 | 92% / 7.9 | 66% / 2.2 | 52 / 32 |
| 5 | 17% | 25% | 37% | 47% | 81% | 0.71 | 92% / 8.1 | 72% / 2.6 | 44 / 33 |
| 6 | 22% | 20% | 43% | 49% | 74% | 0.72 | 92% / 8.3 | 70% / 2.5 | 52 / 65 |

| after day | held-out MBPP pass | HumanEval pass | held-out code agree / tpp k4 / k8 / gated | HumanEval agree / tpp gated | held-out chat agree / tpp gated / NLL | WikiText ppl | day-1 tasks pass (retention) |
|---|---|---|---|---|---|---|---|
| 0 | 35% | 35% | 91% / 3.96 / 5.84 / 7.04 | 96% / 12.77 | 67% / 2.17 / 1.221 | 15.81 | - |
| 1 | 38% | 37% | 91% / 4.02 / 6.00 / 7.19 | 96% / 12.71 | 67% / 2.18 / 1.214 | 15.81 | 38% |
| 2 | 44% | 40% | 91% / 4.02 / 5.96 / 7.30 | 96% / 12.79 | 67% / 2.24 / 1.203 | 15.85 | 41% |
| 3 | 42% | 34% | 91% / 4.03 / 6.00 / 7.61 | 96% / 13.00 | 67% / 2.28 / 1.205 | 15.85 | 45% |
| 4 | 41% | 34% | 91% / 4.02 / 5.96 / 7.76 | 96% / 13.45 | 68% / 2.29 / 1.204 | 15.86 | 47% |
| 5 | 43% | 35% | 91% / 4.03 / 5.99 / 7.59 | 96% / 13.28 | 67% / 2.30 / 1.209 | 15.88 | 48% |
| 6 | 42% | 33% | 91% / 4.01 / 5.95 / 7.88 | 96% / 13.39 | 67% / 2.31 / 1.213 | 15.89 | 50% |

Modelled speed (**model**; big pass 0.133 s resident / 4.9 s SSD-streamed, small 5 ms/token, both quoted from Part 4) on held-out code, gated speculative:
| after day | tokens / big pass | tok/s big resident (big-only 7.5) | tok/s big on SSD (naive 0.2) |
|---|---|---|---|
| 0 | 7.04 | 41.8 | 1.43 |
| 1 | 7.19 | 42.5 | 1.46 |
| 2 | 7.30 | 43.0 | 1.48 |
| 3 | 7.61 | 44.4 | 1.54 |
| 4 | 7.76 | 45.1 | 1.57 |
| 5 | 7.59 | 44.3 | 1.54 |
| 6 | 7.88 | 45.6 | 1.60 |

## arm `main-lr5e-6` (gate 0.5, rationale 0, replay 1, log-all 0, lr 5e-06); days done 6
thresholds: code mean(1-maxprob) > 0.108, chat > 0.342

| day | code deferred | chat deferred | apprentice pass (today's tasks, before sleep) | served pass | teacher-only pass | gate AUROC | stream code: agree / tokens per big pass (gated) | stream chat: agree / tok per pass | sleep items / s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% | 25% | 37% | 59% | 76% | 0.71 | 91% / 6.9 | 66% / 2.1 | 53 / 53 |
| 2 | 3% | 40% | 41% | 43% | 78% | 0.68 | 91% / 7.2 | 67% / 2.3 | 22 / 21 |
| 3 | 19% | 20% | 37% | 51% | 77% | 0.66 | 92% / 8.0 | 69% / 2.4 | 46 / 32 |
| 4 | 12% | 30% | 39% | 49% | 78% | 0.73 | 91% / 8.1 | 65% / 2.2 | 36 / 28 |
| 5 | 9% | 5% | 29% | 34% | 81% | 0.65 | 92% / 8.4 | 71% / 2.6 | 20 / 17 |
| 6 | 15% | 10% | 38% | 44% | 74% | 0.71 | 92% / 8.1 | 69% / 2.5 | 34 / 22 |

| after day | held-out MBPP pass | HumanEval pass | held-out code agree / tpp k4 / k8 / gated | HumanEval agree / tpp gated | held-out chat agree / tpp gated / NLL | WikiText ppl | day-1 tasks pass (retention) |
|---|---|---|---|---|---|---|---|
| 0 | 35% | 35% | 91% / 3.96 / 5.84 / 7.04 | 96% / 12.77 | 67% / 2.17 / 1.221 | 15.81 | - |
| 1 | 33% | 34% | 90% / 3.92 / 5.67 / 7.26 | 96% / 12.50 | 67% / 2.27 / 1.210 | 15.92 | 54% |
| 2 | 28% | 29% | 91% / 3.94 / 5.83 / 7.54 | 96% / 13.10 | 67% / 2.28 / 1.215 | 15.98 | 53% |
| 3 | 38% | 31% | 90% / 3.94 / 5.77 / 7.72 | 96% / 13.18 | 67% / 2.32 / 1.227 | 16.14 | 50% |
| 4 | 35% | 32% | 91% / 3.97 / 5.82 / 7.83 | 95% / 13.11 | 67% / 2.34 / 1.242 | 16.18 | 47% |
| 5 | 38% | 33% | 91% / 3.98 / 5.88 / 7.32 | 96% / 12.72 | 67% / 2.37 / 1.267 | 16.27 | 52% |
| 6 | 32% | 34% | 91% / 3.98 / 5.86 / 7.96 | 96% / 13.20 | 66% / 2.37 / 1.312 | 16.32 | 56% |

Modelled speed (**model**; big pass 0.133 s resident / 4.9 s SSD-streamed, small 5 ms/token, both quoted from Part 4) on held-out code, gated speculative:
| after day | tokens / big pass | tok/s big resident (big-only 7.5) | tok/s big on SSD (naive 0.2) |
|---|---|---|---|
| 0 | 7.04 | 41.8 | 1.43 |
| 1 | 7.26 | 42.8 | 1.47 |
| 2 | 7.54 | 44.1 | 1.53 |
| 3 | 7.72 | 44.9 | 1.56 |
| 4 | 7.83 | 45.4 | 1.59 |
| 5 | 7.32 | 43.1 | 1.48 |
| 6 | 7.96 | 46.0 | 1.61 |

## arm `main` (gate 0.5, rationale 0, replay 1, log-all 0, lr 2e-05); days done 6
thresholds: code mean(1-maxprob) > 0.108, chat > 0.342

| day | code deferred | chat deferred | apprentice pass (today's tasks, before sleep) | served pass | teacher-only pass | gate AUROC | stream code: agree / tokens per big pass (gated) | stream chat: agree / tok per pass | sleep items / s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% | 25% | 37% | 59% | 76% | 0.71 | 91% / 6.9 | 66% / 2.1 | 53 / 25 |
| 2 | 23% | 0% | 26% | 44% | 78% | 0.77 | 89% / 6.5 | 64% / 2.3 | 46 / 21 |
| 3 | 15% | 0% | 9% | 20% | 77% | 0.70 | 88% / 6.4 | 67% / 2.4 | 30 / 14 |
| 4 | 42% | 0% | 16% | 43% | 78% | 0.80 | 88% / 5.8 | 62% / 2.2 | 84 / 18 |
| 5 | 25% | 10% | 17% | 37% | 81% | 0.78 | 89% / 6.9 | 68% / 2.5 | 54 / 70 |
| 6 | 13% | 20% | 15% | 25% | 74% | 0.66 | 89% / 6.7 | 66% / 2.3 | 34 / 32 |

| after day | held-out MBPP pass | HumanEval pass | held-out code agree / tpp k4 / k8 / gated | HumanEval agree / tpp gated | held-out chat agree / tpp gated / NLL | WikiText ppl | day-1 tasks pass (retention) |
|---|---|---|---|---|---|---|---|
| 0 | 35% | 35% | 91% / 3.96 / 5.84 / 7.04 | 96% / 12.77 | 67% / 2.17 / 1.221 | 15.81 | - |
| 1 | 23% | 15% | 89% / 3.81 / 5.41 / 6.66 | 95% / 12.01 | 65% / 2.33 / 1.372 | 16.42 | 36% |
| 2 | 16% | 10% | 88% / 3.74 / 5.18 / 6.12 | 94% / 10.97 | 65% / 2.32 / 1.395 | 16.90 | 25% |
| 3 | 9% | 15% | 86% / 3.66 / 4.97 / 5.41 | 94% / 9.88 | 65% / 2.32 / 1.390 | 16.64 | 18% |
| 4 | 16% | 9% | 87% / 3.73 / 5.13 / 6.21 | 94% / 10.63 | 64% / 2.29 / 1.458 | 17.29 | 32% |
| 5 | 12% | 12% | 87% / 3.74 / 5.18 / 6.07 | 94% / 10.32 | 64% / 2.20 / 1.385 | 17.22 | 25% |
| 6 | 10% | 10% | 86% / 3.67 / 4.99 / 5.41 | 93% / 9.77 | 64% / 2.22 / 1.391 | 17.46 | 23% |

Modelled speed (**model**; big pass 0.133 s resident / 4.9 s SSD-streamed, small 5 ms/token, both quoted from Part 4) on held-out code, gated speculative:
| after day | tokens / big pass | tok/s big resident (big-only 7.5) | tok/s big on SSD (naive 0.2) |
|---|---|---|---|
| 0 | 7.04 | 41.8 | 1.43 |
| 1 | 6.66 | 40.0 | 1.35 |
| 2 | 6.12 | 37.3 | 1.24 |
| 3 | 5.41 | 33.7 | 1.10 |
| 4 | 6.21 | 37.8 | 1.26 |
| 5 | 6.07 | 37.1 | 1.23 |
| 6 | 5.41 | 33.7 | 1.10 |

## arm `noreplay-lr5e-6` (gate 0.5, rationale 0, replay 0, log-all 0, lr 5e-06); days done 6
thresholds: code mean(1-maxprob) > 0.108, chat > 0.342

| day | code deferred | chat deferred | apprentice pass (today's tasks, before sleep) | served pass | teacher-only pass | gate AUROC | stream code: agree / tokens per big pass (gated) | stream chat: agree / tok per pass | sleep items / s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% | 25% | 37% | 59% | 76% | 0.71 | 91% / 6.9 | 66% / 2.1 | 53 / 37 |
| 2 | 3% | 45% | 42% | 43% | 78% | 0.70 | 91% / 7.2 | 67% / 2.3 | 12 / 11 |
| 3 | 18% | 30% | 34% | 45% | 77% | 0.60 | 92% / 7.9 | 69% / 2.4 | 24 / 19 |
| 4 | 22% | 20% | 41% | 52% | 78% | 0.77 | 91% / 7.5 | 66% / 2.2 | 26 / 16 |
| 5 | 12% | 15% | 29% | 38% | 81% | 0.72 | 92% / 7.9 | 71% / 2.6 | 15 / 10 |
| 6 | 26% | 20% | 36% | 47% | 74% | 0.74 | 92% / 7.6 | 69% / 2.4 | 30 / 11 |

| after day | held-out MBPP pass | HumanEval pass | held-out code agree / tpp k4 / k8 / gated | HumanEval agree / tpp gated | held-out chat agree / tpp gated / NLL | WikiText ppl | day-1 tasks pass (retention) |
|---|---|---|---|---|---|---|---|
| 0 | 35% | 35% | 91% / 3.96 / 5.84 / 7.04 | 96% / 12.77 | 67% / 2.17 / 1.221 | 15.81 | - |
| 1 | 35% | 32% | 90% / 3.92 / 5.69 / 7.30 | 96% / 12.54 | 67% / 2.27 / 1.209 | 15.92 | 56% |
| 2 | 32% | 33% | 91% / 3.95 / 5.81 / 7.46 | 96% / 12.77 | 67% / 2.27 / 1.215 | 15.97 | 50% |
| 3 | 35% | 31% | 91% / 3.95 / 5.83 / 7.27 | 96% / 12.66 | 67% / 2.28 / 1.212 | 15.96 | 54% |
| 4 | 33% | 32% | 91% / 3.95 / 5.78 / 7.34 | 96% / 12.53 | 67% / 2.31 / 1.220 | 16.06 | 41% |
| 5 | 32% | 30% | 91% / 3.97 / 5.86 / 7.08 | 96% / 12.27 | 67% / 2.30 / 1.217 | 16.03 | 43% |
| 6 | 27% | 31% | 91% / 3.98 / 5.93 / 7.80 | 96% / 12.88 | 67% / 2.29 / 1.219 | 16.00 | 44% |

Modelled speed (**model**; big pass 0.133 s resident / 4.9 s SSD-streamed, small 5 ms/token, both quoted from Part 4) on held-out code, gated speculative:
| after day | tokens / big pass | tok/s big resident (big-only 7.5) | tok/s big on SSD (naive 0.2) |
|---|---|---|---|
| 0 | 7.04 | 41.8 | 1.43 |
| 1 | 7.30 | 43.0 | 1.48 |
| 2 | 7.46 | 43.7 | 1.51 |
| 3 | 7.27 | 42.8 | 1.47 |
| 4 | 7.34 | 43.2 | 1.49 |
| 5 | 7.08 | 42.0 | 1.44 |
| 6 | 7.80 | 45.2 | 1.58 |

## Post-hoc gate analysis, arm `main-lr5e-6` (same apprentice each day; only the serving threshold varies)
Re-calibrated = threshold re-set each morning so that 50% of the *held-out* tasks would defer (uses the current apprentice's confidence; no labels).
| day | fixed day-0 threshold: defer / served | re-calibrated 50%: defer / served | defer 10% (lowest-confidence): served | defer 30% (lowest-confidence): served | defer 50% (lowest-confidence): served | defer 70% (lowest-confidence): served | defer 90% (lowest-confidence): served | teacher-only | apprentice alone |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% / 59% | 48% / 59% | 41% | 49% | 61% | 67% | 70% | 76% | 37% |
| 2 | 3% / 43% | 44% / 61% | 46% | 57% | 65% | 70% | 76% | 78% | 41% |
| 3 | 19% / 51% | 43% / 54% | 45% | 52% | 60% | 69% | 75% | 77% | 37% |
| 4 | 12% / 49% | 52% / 65% | 47% | 57% | 65% | 73% | 77% | 78% | 39% |
| 5 | 9% / 34% | 58% / 60% | 35% | 46% | 56% | 71% | 77% | 81% | 29% |
| 6 | 15% / 44% | 50% / 62% | 42% | 49% | 62% | 68% | 70% | 74% | 38% |

## Post-hoc gate analysis, arm `main-lr1.5e-6` (same apprentice each day; only the serving threshold varies)
Re-calibrated = threshold re-set each morning so that 50% of the *held-out* tasks would defer (uses the current apprentice's confidence; no labels).
| day | fixed day-0 threshold: defer / served | re-calibrated 50%: defer / served | defer 10% (lowest-confidence): served | defer 30% (lowest-confidence): served | defer 50% (lowest-confidence): served | defer 70% (lowest-confidence): served | defer 90% (lowest-confidence): served | teacher-only | apprentice alone |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% / 59% | 48% / 59% | 41% | 49% | 61% | 67% | 70% | 76% | 37% |
| 2 | 33% / 63% | 51% / 71% | 52% | 64% | 71% | 74% | 78% | 78% | 45% |
| 3 | 25% / 51% | 51% / 62% | 41% | 55% | 61% | 68% | 75% | 77% | 35% |
| 4 | 20% / 54% | 35% / 60% | 48% | 57% | 65% | 70% | 78% | 78% | 42% |
| 5 | 17% / 47% | 56% / 68% | 43% | 55% | 64% | 74% | 80% | 81% | 37% |
| 6 | 22% / 49% | 44% / 61% | 45% | 53% | 63% | 67% | 71% | 74% | 43% |

## Post-hoc gate analysis, arm `logall-lr5e-6` (same apprentice each day; only the serving threshold varies)
Re-calibrated = threshold re-set each morning so that 50% of the *held-out* tasks would defer (uses the current apprentice's confidence; no labels).
| day | fixed day-0 threshold: defer / served | re-calibrated 50%: defer / served | defer 10% (lowest-confidence): served | defer 30% (lowest-confidence): served | defer 50% (lowest-confidence): served | defer 70% (lowest-confidence): served | defer 90% (lowest-confidence): served | teacher-only | apprentice alone |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% / 59% | 48% / 59% | 41% | 49% | 61% | 67% | 70% | 76% | 37% |
| 2 | 14% / 50% | 48% / 67% | 49% | 61% | 67% | 75% | 77% | 78% | 40% |
| 3 | 10% / 40% | 54% / 61% | 40% | 55% | 59% | 66% | 72% | 77% | 33% |
| 4 | 6% / 40% | 50% / 64% | 43% | 53% | 64% | 70% | 75% | 78% | 35% |
| 5 | 3% / 35% | 40% / 54% | 40% | 51% | 59% | 70% | 78% | 81% | 33% |
| 6 | 0% / 37% | 52% / 59% | 44% | 55% | 58% | 64% | 69% | 74% | 37% |

## Post-hoc gate analysis, arm `main` (same apprentice each day; only the serving threshold varies)
Re-calibrated = threshold re-set each morning so that 50% of the *held-out* tasks would defer (uses the current apprentice's confidence; no labels).
| day | fixed day-0 threshold: defer / served | re-calibrated 50%: defer / served | defer 10% (lowest-confidence): served | defer 30% (lowest-confidence): served | defer 50% (lowest-confidence): served | defer 70% (lowest-confidence): served | defer 90% (lowest-confidence): served | teacher-only | apprentice alone |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48% / 59% | 48% / 59% | 41% | 49% | 61% | 67% | 70% | 76% | 37% |
| 2 | 23% / 44% | 46% / 60% | 34% | 48% | 62% | 71% | 77% | 78% | 26% |
| 3 | 15% / 20% | 38% / 35% | 18% | 30% | 45% | 59% | 72% | 77% | 9% |
| 4 | 42% / 43% | 36% / 40% | 22% | 37% | 49% | 61% | 71% | 78% | 16% |
| 5 | 25% / 37% | 53% / 57% | 25% | 41% | 55% | 66% | 77% | 81% | 17% |
| 6 | 13% / 25% | 42% / 40% | 23% | 37% | 45% | 58% | 70% | 74% | 15% |

## No-learning control vs arms on each day's new tasks (stream, before that night's sleep)
Control = the day-0 apprentice on every day's tasks (same fixed gate). Tokens per big pass = gated speculative (entropy > 1.0 or 32 drafts).
| day | control: tok/big pass / pass / served | main: tok/big pass / pass / served | main-lr5e-6: tok/big pass / pass / served | main-lr1.5e-6: tok/big pass / pass / served | logall-lr5e-6: tok/big pass / pass / served | noreplay-lr5e-6: tok/big pass / pass / served |
|---|---|---|---|---|---|---|
| 1 | 6.89 / 38% / 60% | 6.91 / 37% / 59% | 6.91 / 37% / 59% | 6.91 / 37% / 59% | 6.91 / 37% / 59% | 6.91 / 37% / 59% |
| 2 | 6.73 / 43% / 68% | 6.54 / 26% / 44% | 7.18 / 41% / 43% | 6.86 / 45% / 63% | 7.60 / 40% / 50% | 7.17 / 42% / 43% |
| 3 | 7.16 / 38% / 64% | 6.45 / 9% / 20% | 8.01 / 37% / 51% | 7.47 / 35% / 51% | 8.26 / 33% / 40% | 7.87 / 34% / 45% |
| 4 | 7.36 / 40% / 64% | 5.83 / 16% / 43% | 8.08 / 39% / 49% | 7.89 / 42% / 54% | 8.45 / 35% / 40% | 7.55 / 41% / 52% |
| 5 | 7.39 / 30% / 61% | 6.93 / 17% / 37% | 8.38 / 29% / 34% | 8.15 / 37% / 47% | 8.56 / 33% / 35% | 7.90 / 29% / 38% |
| 6 | 7.70 / 40% / 62% | 6.70 / 15% / 25% | 8.06 / 38% / 44% | 8.27 / 43% / 49% | 8.84 / 37% / 37% | 7.58 / 36% / 47% |
| mean days 2-6 | 7.27 / 38% / 64% | 6.49 / 17% / 34% | 7.94 / 37% / 44% | 7.73 / 40% / 53% | 8.34 / 36% / 40% | 7.61 / 36% / 45% |
