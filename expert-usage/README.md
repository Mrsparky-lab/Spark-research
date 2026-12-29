# Part 5b, draft: how DeepSeek-V4.1-Flash actually uses its experts, and what that means for SSD offload

**Status:** pilot, single session, single seed (29 Dec 2026). The routing data is **measured**. The tokens/s figures at the end are **modelled** from it, with the constants listed.

## What was done

- A research build of a GB10 inference engine served DeepSeek-V4.1-Flash (2.9-bit EXL3 mixed quant, tensor-parallel over two DGX Sparks). It logged every decode window's router output on rank 0:
  - for each of the 40 MoE layers, the chosen routed experts and weights (6 of 384 per token, after the engine's top-p 0.85 expert pruning; the shared expert is excluded);
  - every 32nd window, the router's input hidden state.
- Logging forces eager (non-graphed) windows but does not change routing. The build's greedy output matched the deployed engine byte-for-byte on 8/8 reference prompts.
- Corpus: 165 public prompts, decoded greedy, single stream, thinking off. The prompts were code (CodeAlpaca/MBPP/HumanEval-style), chat (UltraChat-style) and 40 short factual questions.
  - In total: 54,096 accepted decode tokens, 19,988 verify windows, 40 layers.
  - Rejected speculative-draft rows are dropped. Only rows that became output are analysed.
- Offline analysis (`code/an5b.py`, numpy):
  - skew;
  - per-layer expert-cache hit rate vs cache size;
  - next-layer predictability;
  - an SSD-offload speed model.

Prompt routing (prefill) was not logged; decode only.

## Results

### Usage skew (per layer, averaged over 40 layers)

| hottest experts | share of routed hits |
|---|---|
| top 5% (19 of 384) | 27.5% |
| top 10% (38) | 40.4% (range by layer 29.7-45.8%) |
| top 20% (77) | 58.6% |
| top 50% (192) | 87.8% |

- Routing entropy is 7.70 bits vs 8.58 for uniform.
- Only 4.7 of 384 experts per layer were never used in 54k tokens.
- **Skew is real but mild.** Top-10% experts get 4x their fair share, but the long tail still carries most traffic.
- After pruning, a token uses 4.89 routed experts per layer on average, not 6.
- One verify window (3.5 rows, 2.7 accepted) touches 12.0 distinct experts per layer.

### Expert-cache hit rate vs cache size (per-layer cache, same size every layer)

| cache size (share of each layer's experts) | LRU hit rate | static "hot set" from the first half, scored on the second half |
|---|---|---|
| 5% | 58% | 26% |
| 10% | 72% | 38% |
| 20% | 85% | 55% |
| 25% | 88% | 62% |
| 30% | 91% | 68% |
| 50% | 96% | 85% |
| 75% | 99% | 96% |

- **Recency beats popularity by a wide margin.** A 10% LRU cache hits 72%, while the best fixed 10% hot set hits 38%.
- Consecutive tokens reuse experts heavily, and that reuse shifts with the prompt. This contrasts with the tiny memory-table model in Parts 5c/5d, where a pinned hot set won.

### Can the next layer's experts be predicted early?

| predictor | L+1 | L+2 | L+3 |
|---|---|---|---|
| layer L+d's router applied to layer L's router input ("pre-gating"; 86,880 sampled rows) | **78.6%** | 71.6% | 65.6% |
| co-occurrence table from layer L's experts | 33.2% | 32.7% | 31.8% |
| previous token's experts at the same layer | 34.3% | 34.5% | 34.6% |

The figures are top-6 recall of the actual routed set.

- Sanity check: applying layer L's own router to its own input reproduced the logged choice 100% of the time.
- **Pre-gating works:** ~4 of every 5 next-layer experts are known one layer ahead from the hidden state. Expert IDs alone are a poor predictor (~33%).

### Modelled SSD offload (decode, single stream)

Assumptions:
- every expert miss reads one whole expert (13.3 MB at 2.9 bits, measured from the pack), split across the two Sparks' NVMe drives (~12 GB/s combined, **assumed**);
- 10 ms/token when all weights are in memory (~100 tok/s, the deployed engine's code-decode rate);
- prefetch hides the predicted 78.6% of misses behind the current layer's compute, capped at the compute time;
- per-token accounting (ignores speculative windows sharing experts).

| per-layer cache | SSD MB/token (LRU) | tok/s, no prefetch | tok/s, with prefetch |
|---|---|---|---|
| 10% | 723 | 14 | 17 |
| 25% | 304 | 28 | 40 |
| 30% | 243 | 33 | 49 |
| 50% | 109 | 52 | 84 |
| 75% | 31 | 80 | 95 |

(`results/res5b.json` also has the static hot-set rows. They are much worse at every size.)

## Verdict (honest)

- Offloading DeepSeek-V4.1-Flash's experts to SSD on a Spark only stays near full speed with **≥ 50% of each layer's experts in memory, LRU-managed, plus pre-gating prefetch**: modelled 84 tok/s vs ~100 all-in-memory.
- At 25% resident it drops to ~40 tok/s even with prefetch.
- The routing is too spread out (4.9 experts × 40 layers per token, 12 per layer per verify window) for a small hot set to work.
- What would make it viable:
  - a recency (LRU) cache rather than a pinned hot set;
  - the one-layer-ahead hidden-state predictor (~79% recall);
  - fetch sizes smaller than a whole expert. Not tested here.
- No engine work follows from this automatically. The model already fits in memory across two Sparks; this matters only for a single-Spark or larger-model setup.

## Limits

- One session, 54k decode tokens, one quantisation. Prefill routing not logged.
- Hidden-state samples are every 32nd window. Hit rates are per layer with equal sizes; a global budget split by layer skew might do a little better.
- The speed model is simple: SSD bandwidth and overlap are assumptions, not measurements. Random-read efficiency for 13 MB reads was not measured here.
- Single-stream only. Multi-stream batches would touch more distinct experts per step.

## Files

| file | what |
|---|---|
| `code/an5b.py` | parses the route log (40-byte header + ids + picks + weights per layer per window), keeps accepted rows, computes everything above |
| `results/res5b.json` | all numbers, incl. per-layer top-10% shares and static-hot-set rows |
| the logging patch | `../deepseek-speedups/code/9102-p5b-route-log.patch` |

No weights, prompts from private sources or raw route logs are committed. The raw logs (~1.1 GB) stay on the test machine.
