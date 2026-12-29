# Part 4, pilot, draft: recall-on-demand (small resident model, big model only when needed)

**Status: pilot / draft.** These are single-seed, one-session measurements (29 Dec 2026) on one DGX Spark (GB10, 121 GB unified memory, NVMe SSD). One model pair and about 200k tokens of public text. "Measured" means it ran here. Numbers marked **model** are back-of-envelope arithmetic built on the measured numbers.

**Question.** A small model stays resident in memory. It handles most tokens and "recalls" a big model only when it is unsure. If recalls are rare enough, the big model's weights could live on slower storage (an SSD) instead of in memory.

## Setup

| | |
|---|---|
| small | Qwen2.5-0.5B-Instruct, BF16 (~1 GB) |
| big | Qwen2.5-14B-Instruct, BF16 (29.5 GB on disk) |
| tokenizer | shared (same Qwen2.5 vocabulary, 151,936 tokens) |
| data | 202,554 scored tokens in 1,024-token windows, ~66k per domain: **code** = HumanEval prompts + canonical solutions, then MBPP test problems + reference code; **chat** = UltraChat-200k `test_sft` conversations in the Qwen chat template (user and assistant turns); **prose** = WikiText-103 test articles (de-tokenised) |
| pass | Teacher-forced. For every position: small and big argmax, small entropy / max-prob / top1-top2 margin / top-5, and small and big log-prob of the true next token. The first 16 positions of each window are dropped from the statistics (199,386 tokens analysed). |
| speed (measured, batch 2 x 1024, teacher-forced) | small 9.7k tok/s, big 1.66k tok/s |

The pair is 0.5B / 14B, not 0.5B / 32B. A 32B model in BF16 (~65 GB) did not fit the disk budget on this machine (the machine must keep at least 30 GB free). The gap between this pair is still large: perplexity 6.37 vs 3.80.


> **Clock note:** this part ran on a node whose GPU clock was capped at 2,200 MHz (normally ~2,500 MHz under load) for thermal reasons. Agreement rates, AUROC, recall curves and pass rates are unaffected. Timing figures (e.g. 14B BF16 at ~7.5 tokens/s) may be slightly low; the 14B decode is mostly memory-bandwidth-bound (~210 GB/s of weight reads per second), and memory clocks were not capped, so the effect should be small. SSD read rates are unaffected.

## 1. Agreement (measured)

| domain | small == big argmax | small top-1 acc | big top-1 acc | big argmax in small top-5 | small ppl | big ppl |
|---|---|---|---|---|---|---|
| code | **80.1%** | 73.4% | 80.2% | 95.7% | 3.05 | 2.33 |
| chat | **67.0%** | 59.9% | 64.7% | 89.8% | 5.69 | 4.38 |
| prose (wiki) | **59.7%** | 45.7% | 60.1% | 83.6% | 14.90 | 5.39 |
| all | **68.9%** | 59.7% | 68.3% | 89.7% | 6.37 | 3.80 |

The small model already agrees with the big one on about 7 tokens in 10, and on 4 in 5 for code. Factual prose is where it falls behind, because it lacks the knowledge, not the syntax.

## 2. Does small-model confidence predict trouble? (measured, AUROC)

| target | signal | code | chat | prose | all |
|---|---|---|---|---|---|
| small argmax != big argmax | entropy | 0.83 | 0.81 | 0.78 | 0.81 |
| | 1 - max-prob | **0.85** | **0.83** | **0.82** | **0.84** |
| | -margin | 0.85 | 0.82 | 0.81 | 0.84 |
| small wrong AND big right (true token) | entropy | 0.78 | 0.70 | 0.65 | 0.71 |
| | 1 - max-prob | 0.81 | 0.73 | 0.68 | 0.74 |
| | -margin | **0.82** | **0.75** | **0.70** | **0.76** |
| top-20% of big-vs-small log-prob gain | entropy | 0.84 | **0.77** | **0.74** | **0.80** |
| | 1 - max-prob | **0.86** | 0.76 | 0.72 | 0.79 |

The small model knows reasonably well *when* it disagrees with the big model (AUROC about 0.84). It knows less well whether the big model would actually have been *right* (AUROC about 0.74). Entropy is the best of the three signals for predicting where the big model adds the most probability mass. Max-prob or margin is best for predicting a different argmax. None of these signals is near-perfect.

## 3. Recall curve: fraction of tokens sent to big vs quality kept (measured, teacher-forced)

For a threshold on a small-model confidence signal, the recalled tokens are scored with the big model's distribution and all other tokens with the small model's. Two quality measures are reported. "Gap closed" = (small NLL - mixed NLL) / (small NLL - big NLL). "Big argmax recovered" = fraction of positions where the policy's argmax equals the big model's.

**Entropy gate, all domains:**

| recall rate | 0% | 2% | 5% | 10% | 15% | 20% | 30% | 40% | 50% | 70% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed ppl | 6.37 | 6.11 | 5.79 | 5.38 | 5.06 | 4.81 | 4.46 | 4.22 | 4.03 | 3.84 | 3.80 |
| ppl gap closed | 0 | 8% | 19% | 33% | 45% | 54% | 69% | 80% | 89% | 98% | 100% |
| big argmax recovered | 68.9% | 70.6 | 72.7 | 75.9 | 78.9 | 81.8 | 86.9 | 91.3 | 94.9 | 99.0 | 100 |

**Per domain (entropy gate, ppl gap closed / big argmax recovered):**

| recall rate | 10% | 20% | 30% | 50% |
|---|---|---|---|---|
| code | 31% / 85.8% | 54% / 90.3% | 74% / 93.9% | 97% / 98.1% |
| chat | 38% / 74.2% | 58% / 80.4% | 70% / 85.8% | 89% / 93.9% |
| prose | 21% / 67.4% | 38% / 73.7% | 53% / 79.5% | 76% / 89.4% |

**Oracle (recall exactly where small and big argmax differ), all domains:** 10% recall closes 75% of the gap, 20% closes 98%, and about 31% recovers 100% of the big argmax. The real gate needs roughly **twice as many recalls** as an oracle for the same quality. In the "oracle" rows, mixing per token can beat big-only perplexity because the oracle peeks at the answer. That is an artefact, not a real gain.

The 1 - max-prob gate gives almost the same curve (e.g. 20% recall closes 49% of the gap, 82.8% argmax). The full curves are in `results/analysis.json`.

**Bottom line for teacher-forced quality:** to get about 90% of the big model's perplexity benefit you must recall about **half of all tokens** (code: about 40%, prose: more than 60%). A recall rate of 5-10% keeps only 20-33% of the benefit.

## 4. Run lengths between recalls (measured, entropy gate, one global threshold)

| global recall rate | domain | recall rate in domain | gap between recalls: median / mean / p90 | gaps of 0 (back-to-back) | gaps >= 8 | recall *events* per 1k tokens | tokens per event | mean event length |
|---|---|---|---|---|---|---|---|---|
| 5% | code | 0.8% | 57 / 104 / 280 | 21% | 67% | 6.6 | 151 | 1.23 |
| 5% | chat | 2.2% | 5 / 31 / 77 | 15% | 45% | 19 | 52 | 1.17 |
| 5% | prose | 12.0% | 3 / 7 / 18 | 19% | 30% | 97 | 10 | 1.23 |
| 5% | all | 5.0% | 4 / 15 / 27 | 19% | 34% | 41 | 24 | 1.22 |
| 10% | all | 10% | 2 / 8.5 / 15 | 27% | 20% | 73 | 14 | 1.37 |
| 20% | all | 20% | 1 / 3.9 / 8 | 41% | 11% | 119 | 8.4 | 1.68 |
| 30% | all | 30% | 0 / 2.3 / 5 | 51% | 7% | 147 | 6.8 | 2.04 |

Recalls are **bursty but short**. Most recall events are one or two tokens long, and they are separated by "easy" stretches. With the same threshold, code has very long easy stretches (median 57 tokens at a 5% global rate) and prose has very short ones. Grouping consecutive flagged tokens into one recall *event* only saves 20-50%. A big-model pass over a whole pending stretch (verification, see section 6) is what actually batches the work.

## 5. SSD back-of-envelope

**Measured:** sequential O_DIRECT reads of the 14B safetensors shards from this machine's NVMe reached **5.9-6.1 GB/s** (3 x 4 GB files, `dd bs=16M iflag=direct`). **Measured:** big model resident in memory, greedy decode with KV cache: about 7.5 tok/s (1,057 tokens in 142 s including prefills and test runs).

**Model:** a recall of a dense model streamed from SSD has to read *all* of its weights once (every layer is needed for even one token). Recall latency T = weight bytes / SSD bandwidth:

| big model format | bytes | T at 6 GB/s (measured) | T at 7 GB/s |
|---|---|---|---|
| 14B BF16 | 29.5 GB | 4.9 s | 4.2 s |
| 14B 8-bit | ~15 GB | 2.5 s | 2.1 s |
| 14B 4-bit | ~8 GB | 1.3 s | 1.1 s |
| 32B BF16 | ~65 GB | 10.8 s | 9.3 s |
| 32B 4-bit | ~18 GB | 3.0 s | 2.6 s |

Throughput is about 1 / (t_small + r x T), where r = big passes per generated token. The small model's own time is negligible (about 1-6 ms per token).

| r (big passes / token) | T = 0.5 s | T = 1 s | T = 4.9 s (14B BF16 here) |
|---|---|---|---|
| 1.0 (naive: stream every token) | 2 tok/s | 1 tok/s | 0.2 tok/s |
| 0.21 (measured gated-spec, th 1.0) | 9.5 | 4.7 | 1.0 |
| 0.15 (measured gated-spec, th 2.46) | 13 | 6.7 | 1.4 |
| 0.05 | 40 | 20 | 4.1 |
| 0.02 | 100 | 50 | 10 |

**Viability rule of thumb:** to match a resident big model (~7.5 tok/s here) with T = 0.5-1 s, you need r <= ~0.13-0.27 big passes per token. With today's dense 14B BF16 over a ~6 GB/s SSD (T about 5 s) you need r <= ~0.03, and at that rate the measured quality is near small-only. So SSD recall makes sense **only when the big model does not fit in memory at all**. Even then it is slow: about 1-1.4 tok/s for exact big-model output with this pair, against 0.2 tok/s for naive streaming, a 5-7x gain.

**Prefetch / overlap ideas (not tested):**
- Start the read as soon as entropy *starts rising*. A short look-ahead of the small model's entropy trend gives a few tokens of head-start.
- Stream layer by layer and run each layer as it lands, so latency is max(read, compute), not read + compute.
- Batch recalls across many concurrent users or requests, so one weight sweep serves all pending stretches. This is the main lever for a server.
- A per-domain threshold (code tolerates far fewer recalls).
- For MoE big models only the routed experts are needed per token. That cuts the bytes per recall sharply and is what makes "experts on SSD" more plausible than "dense model on SSD".

## 6. Free-running check (measured, HumanEval first 30 problems, greedy, max 300 new tokens)

| policy | pass@1 | big passes per token | output identical to big-only |
|---|---|---|---|
| small only | 53% (16/30) | 0 | 0% |
| big only | 87% (26/30) | 1.00 | 100% |
| gate, entropy > 1.0 (big replaces the token) | 70% (21/30) | 0.20 | 47% |
| gate, entropy > 2.46 | 57% (17/30) | 0.047 | 20% |
| **gated speculative, th 1.0** (small drafts until unsure / 32 tokens; big verifies the stretch in one pass) | **90%** (27/30) | **0.21** | 93% |
| **gated speculative, th 2.46** | **87%** (26/30) | **0.15** | 87% |

Token-level gating (replace one token, keep going) keeps only part of the big model's quality. Once the small model's continuation drifts, a later recall cannot repair earlier choices. **Gated speculative decoding** lets the small model draft until it is unsure and has the big model verify the whole pending stretch in one pass. It matched big-only quality at 0.15-0.21 big passes per token (about 5-7 tokens per big pass).

The speculative outputs are meant to equal big greedy output exactly. They matched on 26-28 of 30 problems. The few divergences are most likely BF16 numerics (a multi-token verify pass vs one-token decode passes can flip near-ties), but I did not prove that. On 30 problems, 90% vs 87% is noise.

## Verdict (honest)

- **Agreement is high, but the remaining disagreement is hard to target.** The small model matches the big model's argmax on 69% of tokens (80% for code). Its confidence predicts disagreement with AUROC about 0.84, which is useful but not sharp. Getting most of the big model's quality with token-level recall costs about 40-50% recalls, which is far too many for SSD.
- **Speculative recall is the version that works.** In the free-running test, small drafts + big verification over whole stretches gave big-model quality at about 0.15-0.2 big passes per token.
- **"Big weights on SSD" for a dense model: not viable at interactive speed on this hardware.** With a 14B BF16 model at ~6 GB/s that means about 1-1.4 tok/s (**model**). It becomes interesting only if a recall costs <= ~1 s, i.e. <= ~6-7 GB read per recall (a ~4-bit 14B, or the routed experts of a MoE), and/or if recalls from many requests share one weight sweep.
- Single seed, one pair, ~200k tokens, 30 coding problems. Treat every number as a first indication.

## Code

| file | what |
|---|---|
| `code/dl.py` | downloads the model pair and the public data (HF hub) |
| `code/tf_pass.py` | teacher-forced pass, per-token statistics |
| `code/analyze.py` | agreement, AUROC, recall curves, run lengths |
| `code/freerun.py` | free-running HumanEval check: small / big / gate / gated speculative |
| `code/guard.sh` | safety guard: stops the job units if memory runs low or another large model server starts |
| `results/` | `analysis.json`, `freerun.json`, `tf_meta.json` |

Data licences: HumanEval (MIT), MBPP (CC-BY-4.0), WikiText-103 (CC-BY-SA), UltraChat-200k (MIT). Models: Qwen2.5 (Apache-2.0). No weights or datasets are committed.
