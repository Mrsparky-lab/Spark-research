# Part 9a (analysis) + Part 9b (measured): DeepSeek verify-window tuning (experts, router, TP overlap, prefetch)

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


---

# Part 9b, measured: building and testing the Part 9a tuning items on the live two-Spark deployment (29 Dec 2026)

**Status:** research build plus one DeepSeek window (15:15-18:15, 21 engine boots). Single session, single seed. Greedy, thinking off, public prompts only. The deployed engine, its files and its image tag were never modified. The deployed configuration was switched back off at the end, exactly as it was before.

## What was built

All code changes went into one research image, built from the deployed engine's source plus four small patches. Each kernel item is off by default and is switched on by its own **flag file** read at boot on both ranks. The settings-only items use the engine's existing start settings, so one image covers every combination.

| item | change | how it is switched | patch |
|---|---|---|---|
| 1 | Router finishing step: (a) the narrow GEMV at 8 warps per CTA instead of 2 (`RG8`); (b) 8 warps **plus** the score `sqrt(softplus(logit))` computed in the GEMV epilogue, one lane per logit, so the last-arriving CTA only ranks, prunes and groups (`RGSC`). Same operations on the same values, so the same bits. | flag file | `code/9b/patches/9104-research-router-sc.patch` |
| 2 | Routed-expert kernels (gate/up + down, fused epilogue): the only exact launch-level knob is the load prefetch depth (1 → 2; loads only, sums unchanged). Tile and split choices change the fp32 summation order, so they are not exact and were not tried. | flag files `X3PD_GU`, `X3PD_DN` | `9106-research-x3ld-pd.patch` |
| 3a | Pin the inter-Spark transport's proxy thread to a free big core (existing setting `ROCE_CPU=19`) | start setting | none |
| 3b | Chunked/early sends of the gathered partials | **dropped** (see below) | none |
| 4 | Faster input rotation: a port of a community patch to the dense-projection rotation kernel. It uses branchless exact bf16 squares in the folded RMS norm (no sm_121 FP64 converts), computes the norm once and broadcasts it, issues loads early and adds L2 hints. Ported as a second kernel beside the original; no engine upgrade needed. | flag file `ROT2` | `9105-research-rotin-v2.patch` |
| 5 | mHC mixing: the existing setting that moves the deferred projection-coefficient path to windows of ≥ 2 rows (default 6) | start setting | none |
| 6 | L2 prefetch pace 150 → 200 GB/s (existing setting) | start setting | none |

The image also carries the earlier one-line phase-timer patch (`../deepseek-speedups/code/9103-p8-phases-out.patch`, output path changed). Phase timers were **not** switched on for the timed runs, because `sync` mode adds overhead. Per-round time comes from the engine's own per-request decode time ÷ rounds.

## Standalone kernel benchmarks (head Spark GPU, DeepSeek off)

| kernel (decode shapes) | deployed | tuned | exactness |
|---|---|---|---|
| router, 6 rows, 40 layers cycled in a CUDA graph (µs/call) | 48.4 | 8 warps: 34.7; 8 warps + score in epilogue: **29.1** | 0 mismatches in 6,000 comparisons (picks, weights, grouping tables; rows 1-16, prune on/off) |
| router, same, warm (µs/call) | 33.9 | 20.4 / 15.7 | – |
| rotation with folded RMS norm, 6 rows (µs/call) | 10.8 | **6.1** | 0 / 2,400 (incl. all bf16 bit patterns, subnormals) |
| rotation without the fold, 6 rows (µs/call) | 1.11 | 1.08 | same |
| expert gate/up, 40 layers, 6 rows (ms) | 8.84 | 8.66 (prefetch depth 2) | 0 / 8 |
| expert down, same (ms) | 4.91 | 4.88 | 0 / 8 |

- Breakdown of the deployed router's serial tail (6 rows, cold): the GEMV plus last-arrival detection take 23 µs, the top-6 selection 15.6 µs (most of it the softplus/sqrt on 384 logits per row in one 64-thread CTA), the prune 7 µs and the grouping 3 µs.
- The expert benchmark uses synthetic trellis words. Its absolute GB/s is inflated because the per-split inputs are partly L2-resident, so only the relative change is meaningful.

## Window method

- Every configuration got its own boot and was measured the same way.
- **Exactness first:** the 8 fixed reference prompts (single stream, greedy, 256 tokens) were compared byte for byte with the live boot's text. Timing ran **only if all 8 were identical**.
- **Timing:** 3 repeats × (6 code prompts, 6 chat prompts), single stream, 512 tokens, the same prompt families as the 8a/8b windows. Decode tok/s and ms/round come from the engine's per-request `done` lines.
- Every exact configuration produced **the same tokens and the same number of verify rounds** as live: code 2,583 tokens / 676 rounds, chat 1,839 / 871. So the tok/s differences are pure time per round.
- Fork boots always ran with prepared-weight writes off. The prepared-weight sets on both Sparks were checked before and after every boot and never changed (100.2 GiB read from cache, 0 built, 0 written). The on-demand proxy stayed off.
- **Live baseline:** four live boots spread through the window (first, middle, two at the end). Mean: code **97.06 tok/s** (39.29 ms/round), chat **63.97 tok/s** (33.01 ms/round). Spread between live boots: ±0.11 ms/round, i.e. **±0.3%**. That is the noise floor for everything below.
- **Thermal:** SM clocks under load stayed at 2,463-2,541 MHz on both Sparks in every run (the worker's minimum was 2,470). The worker's GPU reached ≤ 78 °C, and its thermal guard logged no throttle during the window, so no run had to be repeated.

### Why two settings first failed the exactness check, and how that was fixed

- `MHC_PROJ_MIN_ROWS=2` (item 5) and the prefetch pace of 200 (item 6) each changed the engine's configuration id. The engine therefore re-measured its draft-cost table at boot.
- The new table changes how many draft rows it verifies per round. Different window sizes change the batched numerics, so 2 of 8 reference texts differed (`I5`, `I6`).
- **The fix:** the research configurations were given a copy of the live cost table, keeping their own id. Those are the only cache files the window created. After that both settings were 8/8 identical (`I5p`, `I6p`).
- The live table file is unchanged (same SHA-256 before and after).

## Results (ms per round and tok/s vs the live mean; 3 repeats each; all rows 8/8 exact)

| config | what | code ms/round (Δ) | code tok/s (Δ) | chat ms/round (Δ) | chat tok/s (Δ) |
|---|---|---|---|---|---|
| live ×4 | deployed image | 39.29 | 97.06 | 33.01 | 63.97 |
| F0 | research image, no flags | 39.25 (−0.05) | 97.17 (+0.1%) | 32.93 (−0.08) | 64.12 (+0.2%) |
| I1a | router 8 warps | 39.21 (−0.08) | 97.25 (+0.2%) | 33.01 (−0.00) | 63.98 (+0.0%) |
| **I1** | router 8 warps + score in epilogue | **38.98 (−0.32)** | **97.84 (+0.8%)** | 32.89 (−0.12) | 64.20 (+0.4%) |
| I2 | expert prefetch depth 2 | 39.21 (−0.08) | 97.25 (+0.2%) | 32.93 (−0.08) | 64.12 (+0.2%) |
| I3a | transport proxy pinned | 39.21 (−0.09) | 97.27 (+0.2%) | 32.94 (−0.07) | 64.09 (+0.2%) |
| I4 | faster rotation | 39.21 (−0.08) | 97.25 (+0.2%) | 32.92 (−0.09) | 64.13 (+0.2%) |
| I5p | mHC deferred path from 2 rows (pinned table) | 39.14 (−0.15) | 97.42 (+0.4%) | 32.77 (−0.24) | 64.43 (+0.7%) |
| **I6p / I6q** | prefetch pace 200 (pinned table), two boots | **38.72 / 38.76 (−0.55)** | **98.51 / 98.38 (+1.4%)** | **32.21 / 32.28 (−0.77)** | **65.56 / 65.42 (+2.4%)** |
| ALLK | kernel items 1+2+4 | 39.00 (−0.30) | 97.80 (+0.8%) | 32.91 (−0.10) | 64.15 (+0.3%) |
| ALL | kernel items + proxy pin | 39.46 (+0.17) | 96.64 (−0.4%) | 33.14 (+0.13) | 63.71 (−0.4%) |
| **BEST** | kernel items 1+2+4 + pace 200 | **38.14 (−1.16)** | **100.00 (+3.0%)** | **31.80 (−1.21)** | **66.39 (+3.8%)** |
| ALL2 | BEST + proxy pin | 37.95 (−1.34) | 100.49 (+3.5%) | 31.59 (−1.42) | 66.83 (+4.5%) |

The 1.3 ms/round of `ALL2` is about 40% of Part 9a's central estimate (3.2 ms). That is roughly where 9a's low bound (1.5 ms) sits, not its central case.

### Per item

- **Item 1 (router):**
  - The score-in-epilogue variant is the only kernel item clearly above noise: −0.32 ms/round on code, −0.12 on chat.
  - 8 warps alone is within noise in the real engine, although the standalone benchmark promised ~0.5 ms.
  - An eager-mode per-call GPU profile (`P0` vs `PK`, same image, flags off vs items 1+2+4) shows the router really dropped by **0.54 ms per window** (1.51 → 0.97 ms). Most of that came back as slower next kernels: gate/up +0.15 ms, experts' input rotation +0.06 ms, attention +0.20 ms.
  - Reading: the router's gate weights and the shared-expert weights are prefetched into L2 at a fixed pace while the router runs. A shorter router leaves less time for that prefetch, so later kernels read more from DRAM.
- **Item 6 (prefetch pace)** is the largest single win: −0.55 ms code, −0.77 ms chat, on two separate boots. It is also the item that lets item 1's saving through. Together (`BEST`) they save more than the sum of the parts: −1.16 vs −0.30 − 0.55 = −0.85 ms on code. The engine's own boot calibration agrees: a 1-row verify takes 21.4 ms at pace 200 against 22.9 ms live.
- **Item 2 (expert prefetch depth):** within noise (−0.08). The expert kernels' remaining gap to the bandwidth ceiling cannot be closed with launch knobs that keep the bits identical. Their tile and split parameters change the fp32 summation order, so they were not tried under the exactness rule.
- **Item 3a (proxy pin):** no measurable effect. Alone it is within noise; added to the kernel items it was +0.17 ms once (`ALL`) and −0.18 ms once (`ALL2` vs `BEST`). Not recommended.
- **Item 3b (chunked sends): dropped.**
  - The transport moves each gather through a CPU proxy, at a measured 10-17 µs per message.
  - Splitting the 80 gathers per window into column chunks multiplies the messages. Each chunk would also need a device-to-proxy signal from inside the expert/projection kernel tails, which the engine's graph-captured windows do not support.
  - At most ~1.8 ms/window of peer wait could be hidden. Per-message latency at 2-4 chunks would eat most of it, and the per-row combine order would have to stay identical.
  - Not attempted beyond this assessment.
- **Item 4 (faster rotation):** bit-exact and 1.8× faster standalone on the RMS-fold path. But in decode almost all rotation calls take the cheap no-fold path (1.1 µs), and the profile shows only −0.02 ms per window. Within noise. The community's 1.8-2.1× figure is real for that kernel, but it is not a decode-time item here.
- **Item 5 (mHC):** the only exact, cheap knob (deferred path from 2 rows) gives −0.15 / −0.24 ms. That is borderline, about 1-2× noise.
  - Kernel-level fusion of the mixing kernels was **not attempted**. The mixing calls are 81 latency-bound launches per window (1.3 ms). Item 1's lesson (a faster kernel mostly moves time into the next kernel's prefetch wait) suggests the gain would be small.
  - Not in `BEST`, because it needs its own pinned table. It could be added the same way.
- **Eager vs graphed:** turning graphs off costs ~3 ms/round (`P0`: 42.25 vs 39.25), in line with Part 8b.

## Best tuned configuration and what switching to it would involve

**`BEST`** = the research image + flag files `RGSC X3PD_GU X3PD_DN ROT2` + prefetch pace 200 + the research configuration's pinned (live) draft-cost table.
- Result: **+3.0% code (97.1 → 100.0 tok/s), +3.8% chat (64.0 → 66.4 tok/s)**.
- Output: byte-identical to the deployed engine on all 8 reference prompts, with identical token and round counts on the 12 timed prompts × 3 repeats.
- `ALL2` (plus the proxy pin) measured 0.2 ms faster once, which is inside the noise of combined runs.
- If the pinned table is removed, the engine re-measures its own table for this configuration. Outputs then differ from today's live text. They are not worse, just verified with different draft lengths. Speed was not measured that way.

## Limits

- One session, one seed, single-stream only. Multi-slot serving was not measured.
- Every config was measured on its own boot. Boot-to-boot drift of the live baseline was ±0.3%, so effects under ~0.15 ms/round are not resolved.
- Exactness was checked on 8 prompts × 256 tokens plus identical token and round counts on 12 prompts × 512 tokens. It is not a proof for all inputs. The kernel-level checks (6,000 + 2,400 + 8 comparisons) support it.
- Short context only (prompts < 200 tokens). At long context attention grows, so the relative gains would shrink.
- The pinned draft-cost table is a copy of the live table measured on 23 Dec. The tuned configuration's own measured table would price verify ~1.5 ms cheaper and might choose longer windows.

## Files (Part 9b)

| file | what |
|---|---|
| `code/9b/patches/9104-research-router-sc.patch` | router: 8-warp narrow kernel with the score in the GEMV epilogue (+ the flag-file switch, `RG8`/`RGSC`) |
| `code/9b/patches/9105-research-rotin-v2.patch` | faster bit-exact rotation kernel beside the original, chosen at load by flag `ROT2` |
| `code/9b/patches/9106-research-x3ld-pd.patch` | expert kernels' prefetch depth by flags `X3PD_GU` / `X3PD_DN` |
| `code/9b/bench/*.cu` | standalone exactness + timing harnesses (compile next to the engine's kernel sources, which are not included) |
| `code/9b/window/` | window runner: boot (flags, settings, prepared-set check), measure (exactness gate, 3 × code/chat timing, clocks), compare, summarise, calibration pinning, the four run plans |
| `results/9b/summary9b.json` | every configuration vs the live mean |
| `results/9b/window/` | per-config summaries, exactness, clock log |
| `results/9b/profile-P0.json`, `profile-PK.json` | eager per-call GPU profiles, flags off vs on |
| `results/9b/bench-*.txt` | standalone benchmark output |
