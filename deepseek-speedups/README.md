# Part 8a-prep, pilot, draft: a CPU-cache drafter on DeepSeek-V4.1-Flash's vocabulary

**Status: pilot / draft, single seed, offline.** One session on one DGX Spark (29 Dec 2026). No DeepSeek model was run locally. The target outputs come from the *vanilla* hosted model, not from the quantised model the local GB10 inference engine serves. Every tokens/s figure below is **modelled** from measured acceptance and measured CPU latency plus quoted round timings. The real check happens later, on the local engine.

**Question.** Part 6d showed that a ~20M-parameter ternary drafter can run from the CPU cache on 5 Cortex-X925 cores without costing the GPU any memory bandwidth. Is such a drafter useful for a DeepSeek-class target that already has a built-in multi-token-prediction (MTP) drafter (~3.6 tokens per verify round)? It could replace the MTP drafter or extend it.

## What was done

1. **Corpus (target outputs).**
   - Model: `deepseek/deepseek-v4.1-flash-1214` through a paid hosted API router. This is the paid endpoint, not a `:free` variant.
   - Settings: temperature 0, reasoning off, max 1,536 output tokens.
   - Prompts are public, drawn from a shuffled pool of 16,110 (MBPP, HumanEval, an 8k CodeAlpaca-20k subset and 7k UltraChat-200k `test_gen` first turns). The cap stopped the run after this many answers per source:
     - CodeAlpaca-20k: 1,210
     - UltraChat-200k: 1,066
     - MBPP: 173
     - HumanEval: 21
   - Result: **2,470 answers, 1.53M answer tokens**: 0.74M code, 0.79M chat. 279 answers (11%) hit the 1,536-token limit and are kept truncated.
   - Spend: **US$2.90** logged per call (account: $2.91 for the day) against a $3 hard cap. Details are in `results/api_spend.json`.
   - The cap was hit after 1.5M tokens instead of the planned 2-5M. The router's "sort by throughput" setting sent ~68% of calls to a provider billing ~$2.85/M output tokens, against a listed $0.06/M. Next time, pin the provider or set a maximum price.
   - DeepSeek's licence (MIT) allows training on these outputs. The corpus is not committed.
2. **Split by prompt id.**
   - Train: 2,111 answers.
   - Dev: 125 answers, used for early stopping.
   - **Held-out test: 234 answers, 142,545 answer tokens** (77,603 code, 64,942 chat). The test answers were never trained on.
3. **Tokenizer:** DeepSeek-V4.1-Flash's own (129,280 tokens). Documents use its chat format with thinking off: `BOS <User> prompt <Assistant> </think> answer EOS`.
4. **Drafter**, following the Part 3 variant-B recipe:
   - BitNet b1.58-style ternary linear layers with 8-bit activations, trained with a straight-through estimator.
   - d=512, 8 layers, 8 heads, context 1,024: **25.2M ternary linear weights (6.3 MB at 2 bits)**.
   - Tied embedding / head (129,280 x 512). On the CPU only the **shortlist head** is read: the 8,191 most frequent answer tokens plus tokens already in the context, as in Part 6b. That is 8.4k rows, 4.3 MB at int8.
   - A one-unit "out-of-shortlist" flag head predicts when the full head is needed.
   - Pretraining: 110M tokens of public instruction data (Magicoder-OSS-Instruct-75K code and UltraChat-200k `train_sft` conversations), loss on answer tokens only. 25 min on the GB10 GPU.
   - Fine-tuning: 20M tokens, 80% target answers / 20% public, lr 5e-4. 6 min.
5. **Offline acceptance.** Teacher-forced pass of the drafter over each held-out answer.
   - With greedy verification, a draft is accepted only if it equals the target's next token. Drafts after the first miss are discarded.
   - So the accepted run from position *i* is the number of consecutive matches starting at *i*. Rounds are walked along the answer; each round also yields one bonus token from the verify pass.
   - Variants: full head (upper bound), shortlist+context head, the same plus flag fallback, and confidence-stopped drafting (stop when the restricted top-1 probability < τ).
6. **CPU decode latency.**
   - The Part 6d kernel (`cpu_drafter_ds.c`): 2-bit ternary + int8 activations, NEON SDOT, int8 head, pinned threads.
   - The exported model has the 8,447-row shortlist head.
   - The kernel gains one option: start at position P0, to time decode at realistic context lengths.

## Results

### Drafter quality (held-out target answers)

| | code | chat | all |
|---|---|---|---|
| top-1 match with the target's next token, shortlist+ctx head | **55.4%** | **30.9%** | 44.2% |
| same, full 129k head | 55.7% | 31.2% | 44.5% |
| same, before fine-tuning on target answers (public pretraining only) | 42.9% | 26.9% | 35.6% |
| answer token inside shortlist ∪ context (any drafter) | n/a | n/a | 91.9% |
| flag says "needs full head" | 0.4% | 3.4% | 1.7% |

The shortlist head costs almost nothing in acceptance: −0.3 points of top-1 against the full head. Using the flag fallback recovers only ~0.1 points. Fine-tuning on 1.3M target-answer tokens raised accepted tokens per round by ~40% over public pretraining alone.

### Accepted tokens per verify round (draft length k; tokens per round = accepted + 1)

Shortlist+context head, always draft k tokens:

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| code | 0.52 | 0.80 | 0.96 | 1.05 | 1.11 | 1.14 | 1.17 | **1.18** |
| chat | 0.29 | 0.38 | 0.42 | 0.43 | 0.44 | 0.44 | 0.44 | **0.44** |
| all | 0.41 | 0.58 | 0.67 | 0.71 | 0.74 | 0.75 | 0.76 | **0.77** |
| all, pretrain only | 0.32 | 0.44 | 0.49 | 0.52 | 0.53 | 0.54 | 0.54 | 0.55 |

**For comparison, the built-in MTP drafter:** 3.6 tokens per round = **~2.6 accepted** (quoted from our engine teardown, local quantised model). That is about 3.4x more than this drafter.

With confidence stopping at τ=0.5, the drafter drafts only 0.9 tokens per round on average and accepts 0.51 (code 0.83). Per drafted token that is much more precise, but the total is lower. All variants, plus the pretrain-only model, are in `results/sim_ft.json`.

### CPU decode latency

Measured: median of 5 runs of 128 greedy tokens, µs/token.

| context position | 5 X925 cores (one cluster) | 10 X925 cores |
|---|---|---|
| 0 | **191** | 134 |
| 256 | 288 | 178 |
| 512 | **384** | 229 |
| 896 | 517 | 295 |

- Weights: 6.3 MB 2-bit + 4.3 MB int8 shortlist head = 10.6 MB. Part 6d's model was 8.5 MB.
- At position 0, greedy output matches the PyTorch fp32 reference 128/128 (max logit difference 0.62 with the int8 head).
- Latency grows ~0.37 µs per context token. That is the plain scalar fp32 attention loop inherited from 6d. Vectorising it, or using a 4-8-bit KV cache, is an obvious fix that was not done here.
- Held-out answer positions average 554 (median 453), so the speed model uses **0.384 ms/token** (5 cores).

### Modelled tokens/s

All rows are **modelled**. The assumptions are listed under the next heading.

| setup | all | code | chat |
|---|---|---|---|
| **(a)** built-in MTP alone (quoted: 3.6 tok/round, 44 ms/round) | **81.8** | 81.8 | 81.8 |
| **(b)** CPU drafter alone (best k / τ), verify cost flat in tokens | 41 | 50 | 34 |
| **(b)** same, verify cost scales with distinct experts loaded | 62 | 67 | 57 |
| **(c)** hybrid: MTP drafts 4, CPU extends while confident; verify flat; extension acceptance independent of MTP success | 87 (+6%) | 91 (+11%) | 82 (+0%) |
| **(c)** same, extension acceptance measured where the CPU drafter itself got the 4 MTP positions right (easy-stretch proxy) | 100 (+22%) | 101 (+24%) | 87 (+7%) |
| **(c)** hybrid, verify cost scales with distinct experts | 79-80 (−3%) | 79-80 | 79 |

### Assumptions behind the speed model

- **Quoted (not measured here):** a 44 ms verify round, of which ~3.5 ms is the MTP draft pass, and 3.6 tokens per round. Both come from our teardown of a GB10 inference engine serving this model over two Sparks (see `cache-tricks/`).
- **MTP draft length** 4, with per-token acceptance p = 0.835. That p solves 1+p+p²+p³+p⁴ = 3.6, assuming independent acceptance.
- **Verify cost vs tokens per round** is the key unknown. Two bounds:
  - **flat**: verifying 5-13 tokens costs the same 40.5 ms.
  - **uniform experts**: 14 ms fixed, plus 26.5 ms × (distinct routed experts touched)/(touched at 5 tokens). Distinct experts per layer are 384·(1−(1−6/384)^n), assuming independent uniform routing. This is pessimistic because real routing is correlated across neighbouring tokens.
- **The CPU drafter** must catch up on the 4 MTP tokens before extending. This costs 4 × 0.384 ms on the critical path; it could be overlapped, but that is not modelled. For (b), the drafter replaces the MTP pass entirely.
- **Hybrid extension** happens only when all 4 MTP drafts are accepted (probability p⁴ ≈ 0.49). τ ∈ {0.5, 0.7, 0.9} and extension cap ∈ {1, 2, 4, 8} were grid-searched per domain, so (c) is slightly optimistic.
- **Target data:** acceptance is against the vanilla model's greedy answers, with thinking off. The local quantised model's greedy path will differ a little.

## Verdict (honest)

- **As a replacement for the built-in MTP drafter: no-go.**
  - The cache-sized drafter accepts 0.77 tokens per round (code 1.18, chat 0.44) against MTP's ~2.6.
  - Modelled speed falls to 41-62 tok/s, 25-50% *slower*.
  - A ~25M ternary model trained on 1.3M target tokens is far from a 3-layer MTP head that reads the target's own hidden states.
- **As an extension of MTP on easy stretches: possible, but it depends on one unmeasured number.**
  - If verifying a few more tokens per round costs little (verify ≈ flat in n), the hybrid models at **+6% to +22%** overall and up to +24% on code.
  - If each extra token pulls in new experts at the uniform-routing rate, it is **−3%: no gain**.
  - The truth for this engine sits between those bounds and has to be measured.
- **Cheap parts that work:** the 8k shortlist + context head (−0.3 points of acceptance; full head needed on only 1.7% of positions), the CPU kernel (191-384 µs/token for a 129k-vocab model), and distillation on target outputs (+40% accepted per round from 1.3M tokens).

**What the DeepSeek window should measure** (in this order, all cheap):

1. Verify-round time vs number of tokens verified (5 → 13) on the real engine. This decides between the flat and uniform bounds above.
2. MTP accepted length per position, so we know how often all 4 MTP drafts are accepted and whether the drafter's easy stretches coincide with MTP's.
3. Re-score `~/p8a-keep` (drafter checkpoint plus tokenised held-out set, kept on the test Spark) against the local engine's own greedy outputs.

If (1) shows ≤ ~1 ms per extra verified token, build the hybrid. Otherwise stop here.

## Limits

- Single seed. One short fine-tune. Training corpus only 1.3M target tokens because of the spend cap. A larger corpus would likely raise acceptance, but not 3x.
- Teacher-forced offline acceptance assumes exact greedy verification. With sampling at temperature > 0 the acceptance rule differs.
- Answers come from the vanilla hosted model at temperature 0 through several providers. Providers may differ slightly in numerics.
- The CPU latency attention path is unoptimised. KV-cache memory traffic at long contexts (fp32, 4 KB per token per layer) was not checked for GPU bandwidth interference; Part 6d tested only short contexts.

## Files

| file | what |
|---|---|
| `code/gen.py` | Corpus generation: greedy, reasoning off, per-call cost log, hard spend cap, 4 retries. The API key is read from a file into the request header only. |
| `code/prep8.py` | Tokenisation, split by prompt id, shortlist (8,191 most frequent train-answer tokens), out-of-shortlist flags, public pretraining text. |
| `code/train8.py` | Ternary drafter with flag head. Answer-token-only loss. Mixed-stream sampling. |
| `code/eval8.py` | Teacher-forced per-position predictions on held-out answers: full head, shortlist+context head, confidence, flag. |
| `code/sim8.py` | Accepted length per round for k=1..8 by domain; speed model (a)/(b)/(c). |
| `code/export8.py`, `code/cpu_drafter_ds.c` | Export with the shortlist head for the Part 6d CPU kernel (uses `cache-tricks/export_ref.py`); kernel with a start-position option. |
| `code/guard.sh` | Safety guard: stops `p8-*` jobs on low memory, low disk or a production LLM server (`LLM_SERVER_PATTERN`). |
| `results/` | `sim_ft.json` (all acceptance tables + speed model), `cpu_bench.jsonl`, training logs, token statistics (`meta.json`), `api_spend.json`. |

---

# Part 8a + 8b, DeepSeek window, draft: measured on the local engine (29 Dec 2026)

Everything below was **measured** on the live two-Spark deployment of a GB10 inference engine serving DeepSeek-V4.1-Flash (2.9-bit EXL3 mixed quant, TP=2), in one ~2-hour window. Single seed, single session. Greedy (temperature 0), thinking off, public prompts only.

The deployed engine was never modified. Runs W1-W5 used the deployed image with logging settings only. Runs W6-W9 used a separate research build with two small patches (`code/9102-p5b-route-log.patch` and `code/9103-p8-phases-out.patch`). That build reproduced the deployed engine's greedy output exactly: 8/8 reference prompts identical. An idle repeat of the deployed engine was also 8/8 identical. Under 4-way concurrent load only 5/8 repeated, because batching changes numerics.

Thermal note: the worker Spark's own thermal guard capped its GPU at 2,400 MHz from 11:51 to 12:05 (zone 93-94 °C during the 4-way corpus run W3). **W4 and W5 timings were taken under that cap** on rank 1. W8 and W9 ran at full clocks.

## 8a: what does one more verified row cost? (the CPU-drafter go/no-go)

Median round time (ms) by rows verified, single stream. A round covers verify + draft pass + host; from the engine's per-round accept log:

| run | context | 2 rows | 3 | 4 | 5 | 6 | ms per extra row |
|---|---|---|---|---|---|---|---|
| W4 | 2K | 32.0 | 35.2 | 38.9 | – | 46.0 | **3.4** (2→4) |
| W4 | 32K | 31.8 | 36.1 | 40.0 | – | – | **4.1** (2→4) |
| W4 | 127K | 33.2 | 36.5 | 40.5 | – | – | **3.7** (2→4) |
| W5 (code, 2.7K tokens) | short | 32.2 | 35.3 | 38.1 | 42.2 | 45.6 | **3.35** (2→6) |
| W8 (code, full clocks) | short | 30.8 | 34.4 | 37.8 | 41.2 | 44.5 | **3.4** (2→6) |
| engine's own boot calibration (verify only) | 220 tok | 27.4 | 30.5 | 34.0 | 37.0 | 39.2 | 2.95 (2→6); 2.6 (5→13) |

- **Each extra checked row costs 3.4-4.1 ms per round** at 2K-127K context. That is more than the verify-only calibration (2.6-3.0 ms), which leaves out per-row host and sampling work. It is nowhere near the ≤ ~1 ms needed.
- Rows above 6 could not be measured at long context. OpenAI `prediction` did not create long windows, because the engine's answer **with** a prediction differed deterministically from its answer without one (different text, same on repeat). So the copy-drafter never matched. The calibration table (5→13 rows: +2.6 ms/row) is the only data above 6 rows.
- The built-in drafter's acceptance by position (W5, code): P(keep > d) = 0.93, 0.87, 0.82, 0.79, 0.72 for d = 1..5. That gives 4.6 tokens per 6-row round. W8 (mixed code): 0.89, 0.79, 0.75, 0.78, 0.73, giving 3.8 tokens/round.
- **Break-even for a hybrid extension:** the round makes ~0.116 tokens/ms (5.27 tokens / 45.6 ms). A 7th row costing ~3.5-3.9 ms (+0.38 ms CPU draft) must therefore add ≥ ~0.45 accepted tokens. It is only reached when all 5 built-in drafts are accepted (p ≈ 0.72), so the CPU drafter's token would need ≥ 0.62 conditional acceptance just to break even. Every further row needs more. The drafter's top-1 on the local engine's own code answers is 0.55. **Expected gain ≤ 0%.**
- **Re-score on the local engine's own greedy answers** (191 held-out prompts from W3; same prompts' vanilla answers for comparison; drafter from 8a-prep, unchanged):

| target answers | top-1 (code / chat) | accepted per round, k=4 (all / code / chat) |
|---|---|---|
| local engine (2.9-bit, this window) | 0.550 / 0.299 | 0.70 / 1.04 / 0.41 |
| vanilla hosted model, same prompts | 0.554 / 0.312 | 0.72 / 1.05 / 0.44 |

The drafter transfers to the local quantised model with only ~3% relative loss. That is not the problem; the per-row verify cost is.

**8a verdict: NO-GO** for building a CPU-drafter extension into the engine. Measured cost is 3.4-4.1 ms per extra checked row against a ≤ 1 ms go line.

## 8b: where does a ~45 ms round go? (megakernel / persistent-verify go/no-go)

Sources:
- W8: the engine's phase timers in `sync` mode (every phase includes its GPU time). The research build only adds a default output path for them.
- W9: the same build with CUDA graphs off and per-call GPU event timing.
- W5: whole-GPU hardware metrics sampled by `nsys --gpu-metrics-devices` (works on GB10) while the deployed engine decoded code.

W8 and W9 decoded the same 32 prompts and produced byte-identical accept logs (5,470 single-stream rounds, 4.49 rows and 3.79 tokens per round on average).

**Per round, W8 (graphs on, average over 6,000 rounds):**

| phase | ms/round |
|---|---|
| verify window (forward pass, graphed) | 39.85 |
| draft candidates (built-in drafter's GPU pass) | 3.26 |
| speculation bookkeeping (`spec`) | 0.38 |
| graph prep + stage + launch + keep | 0.20 |
| draft host steps (pass, chain, wait) | 0.17 |
| host glue (`host`) | 0.11 |
| Engram wait + commit | 0.05 |
| **host / scheduling outside the forward** | **≈ 0.9** |

The live engine's accept log agrees: commit → next round's start is 3.8 ms median. That is the 3.3 ms draft pass plus ~0.5 ms host.

**Inside the verify window, W9 (graphs off, per-call GPU time, ms per window, ~900 kernel calls/window):**

| call | ms | share |
|---|---|---|
| routed experts gate+up (x3ld) | 12.21 | 32% |
| routed experts down (x3ld) | 7.08 | 19% |
| dense projections (EXL3) | 5.66 | 15% |
| TP exchanges (80 per window, includes waiting for the peer) | 3.05 | 8% |
| attention | 1.98 | 5% |
| router GEMV + top-k (40 layers) | 1.75 | 5% |
| bf16 GEMMs | 1.60 | 4% |
| mHC mixing | 1.31 | 3% |
| LM head (1 call) | 1.05 | 3% |
| all other calls | 1.93 | 5% |
| **GPU busy, sum** | **37.62** | |
| eager window wall (W9) | 38.89 | gaps 1.27 ms even without graphs |
| graphed window wall (W8) | 39.85 | (sync-mode phase timing) |

- Turning graphs off costs only +2.7 ms per 6-row round (47.2 vs 44.5 ms). Launch overhead is already mostly removed by the existing CUDA graphs.
- W5 hardware metrics (deployed engine, code decode, 20 s at 10 kHz): the GPU's graphics/compute engine was active 98.5% of the time. Samples with < 10% engine activity were 1.1%, i.e. **~0.5 ms per 45 ms round of true GPU idle**. SMs were < 10% active in 4.0% of samples (~1.8 ms/round): small kernels, tails, TP spin-waits. Mean SM activity was 77%.

**Removable time with a persistent verify loop (accept + sample on the GPU, device-side scheduling, TP2 kept):**

| source | central | optimistic |
|---|---|---|
| host / scheduling outside the forward (W8) | 0.9 | 0.9 |
| in-forward bubbles (graphed wall − GPU busy; W5 idle samples) | 0.5 | 2.2 |
| TP exchange time beyond the ~1.1-1.4 ms wire floor (only if a persistent kernel overlaps the waits) | 0.5 | 1.9 |
| **total, ms per ~45 ms round** | **≈ 1.9** | **≈ 5.0** |

**8b verdict: NO-GO** at the 4 ms/round line. The central estimate is ~2 ms (~4%). Only the optimistic bound, which stacks every uncertain item in favour, crosses 4 ms. **Part 9 (megakernel) is not started.**

The profile points at cheaper targets instead:
- the router (1.75 ms for 40 small GEMVs, roughly 3x its bandwidth floor);
- the routed-expert kernels (51% of GPU time, bandwidth-bound).

These are kernel-level jobs, not a persistent-loop rewrite.

## Window files

| file | what |
|---|---|
| `code/9102-p5b-route-log.patch` | research build: router picks/weights logged per decode window (rank 0), on only when a flag file exists at boot; forces eager windows; routing unchanged |
| `code/9103-p8-phases-out.patch` | research build: default output path for the existing phase timers |
| `code/p58load.py` | load client: greedy, thinking off, optional `prediction`, deadline |
| `code/an8.py` | accept-log analysis: round time by rows, acceptance by position |
| `code/prep_local.py` | tokenises the local engine's answers for the 8a re-score |
| `results/window/` | `an8-*.json` (W4/W5/W8/W9 round tables), `phases-W8.json`, `profile-W9.json`, `sim_dslocal.json` / `sim_dsvan.json` (8a re-score) |
