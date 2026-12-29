# Part 9a, analysis, draft: where the DeepSeek verify window can still be tuned (experts, router, TP overlap)

**Status:** offline analysis, 29 Dec 2026. No model was run for this part.
- **Measured inputs:**
  - the decode route log from the Part 5b/8 window (W7: 19,988 verify windows, 40 layers);
  - the per-call GPU profile from window W9 (6,043 verify windows, eager, rank 0, 4.83 rows per window; `../deepseek-speedups/results/window/profile-W9.json`);
  - the quantisation config of the deployed 2.9-bit EXL3 pack (exact bytes per tensor);
  - a standalone GPU benchmark of the engine's router kernel (source unmodified, synthetic weights, one GB10).
- **Modelled:** everything stated as "removable ms" is an estimate. Each one needs a research build plus a DeepSeek window to confirm.

Setup, as in Part 8: a GB10 inference engine serving DeepSeek-V4.1-Flash (2.9-bit EXL3 mixed quant) with TP=2 over two DGX Sparks. A verify window costs 39.85 ms (graphed, W8) inside a ~44.5 ms round.

## Facts from the engine source that frame everything

- **TP split is by width, not by expert.**
  - Each rank holds all 384 routed experts, but only 1,152 of the 2,304 intermediate columns.
  - The shared expert is split the same way.
  - Router, `wq_a`, `wkv`, the indexer and mHC are replicated on both ranks.
  - So each rank reads half of every distinct expert the window touches:
    - routed expert: **6.66 MB** per rank (3 bpw, layers 0-17 and 26-39) or **5.55 MB** (2.5 bpw, layers 18-25);
    - shared expert: **11.08 MB** per rank per layer (5 bpw).
- **Decode experts** use one grouped GEMV for gate+up and one for down, with the epilogue fused. The shared expert is the 7th slot. Each distinct expert is read once per window for up to 16 rows.
- **Decode router** uses a "narrow" GEMV:
  - 2 warps per CTA, one expert row per warp, 192 CTAs;
  - row tile = rows rounded up to a power of two;
  - then a fused tail: the last-arriving CTA alone (64 threads) runs top-6 selection, the top-p prune, and grouping into the distinct-expert/member lists. The decode config is fixed in code, with no knob.
- **TP exchanges** are strictly serial in a decode window:
  - per layer: attention → gather → mHC → MoE → gather;
  - that is 80 all-gathers of ~10 KB per row, plus embedding and sampling.
- **Overlap already exists in one form.** The engine runs paced L2 prefetch (150 GB/s, up to 12 MiB per site) at three points per layer:
  - after `wq_b`: `wo_a`/`wo_b`;
  - after attention: router gate + shared-expert gate/up;
  - after the MoE: the next layer's attention weights.
  - The f and x sites are issued just before the two exchanges, so weight streaming already fills part of the exchange waits.

## 1. Achieved bandwidth per kernel family (per rank, per verify window)

| kernel | ms/window (W9) | bytes/rank/window | achieved | removable (to ~95% of 240 GB/s) |
|---|---|---|---|---|
| routed + shared experts (`x3ld_epi` gate/up + down) | 19.29 (12.21 + 7.08) | 3.95 GB routed (union, below) + 0.44 GB shared | **228 GB/s** counting all bytes; **213 GB/s** if the shared gate/up come from L2 (gate/up 216, down **207**) | **0.65-1.3 ms** |
| attention/output dense (`dense3`) | 5.65 | 1.70 GB | **301 GB/s apparent**, above the DRAM ceiling, so the L2 prefetch is already serving part of it | ~0 (without prefetch it would be ~7.2 ms) |
| router GEMV + select (`router_gemv`) | 1.75 (43.9 µs × 40) | 0.157 GB (384×5120 bf16 × 40) | **90 GB/s** | **0.5-1.1 ms** (see 1b) |
| head (6 bpw, not prefetched), for reference | 1.05 | 0.248 GB | **236 GB/s** | 0 |

Ceiling used: the measured 234-243 GB/s DRAM read. The head kernel reaches 236 GB/s, so ~95% of 240 is realistic.

### 1a. Expert bytes come from the route log

Distinct routed experts per layer per window ("union") were measured from the log. The estimate for W9 interpolates the measured union-by-row-count curve at W9's 4.83 rows/window: **15.3 per layer → 3.95 GB/rank**. A 4/6-row mix gives 4.03 GB instead, which changes the achieved figure by ~2%.

- The expert kernels already run at **~89-95% of the bandwidth ceiling.**
- Down (207 GB/s, ~86%) is the weaker half. Gate+up is at 216 GB/s from DRAM, or ~240 if the shared gate/up hit L2.
- The emitter passes tiling parameters to the kernels (member tile, n-blocks, splits). A tile/split sweep for the down projection is the realistic route to the 0.65-1.3 ms.

### 1b. Router: why it runs at about a third of bandwidth

Standalone benchmark of the unmodified kernel source (`code/rbench.cu`, synthetic weights; `results/rbench.json`), 5 rows, µs per call:

| config | warm (weights in L2, like after the prefetch) | cold, event-timed (like the profile) | cold, CUDA graph |
|---|---|---|---|
| **deployed:** narrow, 2 warps, + select/prune/group tail | **35.5** | **50.7** | 47.0 |
| same GEMV, no tail | 10.9 | 27.5 | 22.7 |
| narrow, 8 warps, + tail | 23.1 | 37.8 | 36.2 |
| wide (8 warps, 1 expert/warp), + select (no grouping) | 21.8 | 30.9 | 27.7 |

The deployed engine's 43.9 µs/call falls between the warm and cold figures, as expected when the gate is prefetched to L2 shortly before.

- **The weight read is not the problem.** The serial tail costs ~25 µs per call at 5-6 rows, and ~10 µs even at 1 row.
  - In the tail, one 64-thread CTA selects the top-6 of 384 for every row, prunes, and builds the grouping table, after a grid-wide last-arrival fence.
- **Fixes:**
  - (a) 8 warps per CTA: config only, **−0.49 ms/window**, but the config is compiled in.
  - (b) Parallel tail: one warp per row across CTAs, and grouping in a tiny follow-up kernel or the expert kernel's prologue. Target ~25 µs/call → **−0.75 ms**.
  - The floor at 240 GB/s is 0.66 ms/window, so at most −1.1 ms.
- Both fixes keep the selection bit-identical (same logits, same order rules), but that has to be verified.

## 2. TP exchange overlap headroom

- `glue.exchange`: **3.05 ms/window** = 80 calls × 38 µs.
  - Wire time at ~49 KB per call is ~1 µs.
  - The transport's measured one-shot latency is 10-17 µs.
  - So **~1.0-1.3 ms is latency floor**. The other ~1.8 ms is waiting for the peer: rank skew (the second Spark runs at a thermally capped clock) plus a CPU proxy wake-up per message.
- **Is it synchronous with compute?** Yes. Every gathered partial is the input to the next kernel (mHC sums the partials), so no independent compute is left in a single-stream window to hide it behind. Only weight prefetch can fill the gap, and the engine already does that.
- **Options, realistic total 0.5-1.2 ms:**
  - Pin the RoCE proxy thread to a free core. An existing knob, no build: ~0.2-0.4 ms (fewer wake-up delays).
  - Chunked gathers: send the MoE down-projection and `wo_b` partials per column block as tiles finish, so the gather latency overlaps the kernel tail. Fork build, high effort: ~0.5-1.0 ms.
  - Re-tune the L2 prefetch budget and pace (existing `L2PF_*` knobs) so each wait is filled but the prefetch does not compete with the next kernel. Unknown, 0-0.5 ms. Needs a window.
  - Prefetching *experts* during the MoE gather (using the 79% one-layer-ahead pre-gating from Part 5b) is capped by the 24 MiB L2: ~15 distinct experts × 6.6 MB ≈ 100 MB per layer. At best it covers 1-2 experts per layer.

## 3. Do draft rows share experts? (the planning question)

From the route log, per layer, averaged over 40 layers (`results/res9a_route.json`):

| rows in window | windows | union observed | union, independent rows (measured marginals) | union, shuffled random rows | routed GB/rank observed / independent |
|---|---|---|---|---|---|
| 1 | 1,491 | 4.8 | 4.9 | 4.9 | 1.24 / 1.26 |
| 2 | 3,610 | 7.9 | 9.6 | 9.6 | 2.02 / 2.47 |
| 3 | 5,800 | 10.7 | 14.1 | 14.1 | 2.75 / 3.63 |
| 4 | 5,730 | 13.5 | 18.5 | 18.5 | 3.47 / 4.75 |
| 6 | 2,789 | **18.7** | **26.8** | 26.8 | **4.83 / 6.90** |

- **Yes, strongly.**
  - A 6-row window touches 30% fewer distinct experts than 6 independent tokens would. That saves ~2.1 GB/rank, ~8.8 ms/window at 236 GB/s.
  - Two rows of the same window share 1.43 experts per layer, vs 0.19 for random rows. Adjacent rows share 1.63, falling to 1.03 at distance 5.
- **But it is ordinary token locality, not something special about drafts.**
  - The union of *n* consecutive accepted output tokens is almost the same: 17.9 at 6, 13.4 at 4.
  - Rejected draft rows add as many new experts as accepted ones: 2.3-3.1 vs 2.3-3.2 per layer by position.
  - The saving is already banked by the grouped expert kernel.
- **Marginal cost of a verified row:**
  - the k-th row adds ~3.2 → 2.3 new experts per layer, i.e. ~0.6-0.85 GB per rank, i.e. **2.5-3.5 ms**;
  - this accounts for most of the 3.4-4.4 ms extra-row cost measured in Part 8a;
  - rejected rows (~0.8 per window) cost ~2.5 ms/window of expert reads. That is the price of speculation, and only better acceptance reduces it.
- **Can drafting or ordering raise sharing?**
  - Ordering cannot: the union is a set.
  - The same token id shares 2.0 of ~4.9 experts per layer with its previous occurrence, so routing is partly predictable from the token.
  - A drafter could break near-ties between candidates in favour of tokens whose experts are already in the window. Even then the bytes at stake are capped by the ~2.5 ms of rejected-row cost, and changing which candidate is drafted only matters for rejected rows.
  - Per-row stricter expert pruning would change accepted outputs, so it is lossy and excluded.
  - **Verdict:** no worthwhile tuning target here beyond what the engine already does.

## 4. Ranked tuning targets (ms per verify window; round ~44.5 ms)

| # | target | est. saved | effort | risk | needs a research build + DeepSeek window? |
|---|---|---|---|---|---|
| 1 | Router: parallel select/group tail (or 8-warp CTAs as a first step) | **0.5-0.9** (8 warps alone: 0.49) | low-medium (one kernel + a config line) | low (bit-exact, must verify) | build yes. The kernel side can be checked offline with `rbench.cu` |
| 2 | Expert down (+ gate/up) GEMV tiling sweep toward ~95% of bandwidth | **0.65-1.3** | medium (parameter sweep), high if kernel changes are needed | low | yes |
| 3 | TP exchange: pin the proxy thread (knob) → then chunked gathers overlapping the down/`wo_b` tails | **0.2-0.4** (knob) / **+0.5-1.0** (chunked) | knob: trivial / chunked: high | knob low / chunked high (transport + determinism) | knob: window only. Chunked: build + window |
| 4 | Faster input rotations (`rot_in`, 1.0 ms/window; a newer upstream patch claims 1.8-2.1×) | ~0.4-0.5 | medium (rebase onto newer upstream) | medium | yes |
| 5 | mHC kernels (1.3 ms for ~79 MB, latency-bound, 81 calls/window) | ~0.3-0.5 | medium | low | yes |
| 6 | L2 prefetch budget/pace re-tune | 0-0.5 | knob only | low | window only |
| - | dense attention projections (`dense3`) | ~0 | - | - | already at/above the DRAM ceiling thanks to the prefetch |
| - | draft-row expert sharing | ~0 extra | - | - | already exploited by the grouped kernel |

**Total, realistic:**
- **~3.2 ms/window central (range 1.5-5.5)**, on a ~44.5 ms round with unchanged tokens per round.
- That is **≈ +7.5% tok/s (range +3.5% to +14%)**: e.g. ~108 → ~116 tok/s on code decode.
- Context: the window's pure DRAM floor is 6.94 GB/rank ≈ **28.9 ms**, against 37.6 ms of GPU time (W9, eager). About 9 ms of headroom exists in principle, but much of it is latency (attention 2.0 ms at short context, exchange, launches), not bandwidth.
- The earlier "+12-20%" hope for tuning plus overlap is reachable only at the top of this range: every item above would have to land, including the chunked-gather overlap.

## Limits

- Single session, single seed.
- The route log (W7: code/chat/factual prompts, 3.5 rows/window) and the profile (W9: mixed code, 4.83 rows/window) come from different runs of the same research build. The union for W9 is interpolated from W7's curve, and workload mix could move it by ~5-10%.
- The profile is eager (graphs off), rank 0 only, and event-timed per call. Graphed windows and the other rank may differ, and rank-1 kernel times were not logged.
- Whether the prefetched bytes (shared gate/up, router gate, attention weights) actually hit L2 at kernel time is inferred from the source and the above-ceiling `dense3` rate, not measured. Nsight L2 counters in a window would settle it.
- The router benchmark uses synthetic weights and inputs. Selection cost depends little on the values, but the real tail with real logits was not timed separately.

## Files

| file | what |
|---|---|
| `code/an9a.py` | route-log analysis: union by row count, independent/shuffled/consecutive baselines, pairwise and same-token overlap, new experts by row position |
| `code/qbytes.py` | exact per-layer tensor bytes from the pack's quantisation config |
| `code/rbench.cu` | standalone timing harness for the engine's router kernel. Compile next to the engine's `router_gemv.cu`, `router_narrow.cuh` and `common/cp_async.cuh` (not included here) |
| `code/summarise9a.py` | combines profile + unions + bench into the tables above |
| `results/res9a_route.json`, `results/rbench.json`, `results/summary9a.json` | all numbers |

No weights, raw route logs or engine source are committed.
