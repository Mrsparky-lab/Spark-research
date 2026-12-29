# Part 6, pilot, draft: cache-resident tricks on GB10

**Status: pilot / draft.** These are one-machine measurements from one session (29 Dec 2026) on one DGX Spark (GB10: 48 SMs, 24 MiB GPU L2, 10x Cortex-X925 + 10x Cortex-A725, LPDDR5X shared by CPU and GPU, CUDA 13.0, driver 580, default clocks). The models are the tiny TinyStories transformers from Part 3 (`small-models/`):

| model | shape | linear weights | packed size |
|---|---|---|---|
| **B** ternary | 8 layers, d=448, 7 heads, vocab 8,192 | 19.3 M | 4.8 MB (2-bit) + 7.3 MB BF16 tied head/embedding |
| **C** ternary deep-thin | 16 layers, d=320, 5 heads | 19.7 M | 4.9 MB + 5.2 MB |

None of the timings use a large model. Statements about a DeepSeek-class target are **models built from earlier measured numbers**, not measurements.

Four questions:

- **6a:** Does a drafter pinned in GPU L2 stay fast while a big model streams weights through DRAM?
- **6b:** How much of the output head can a vocabulary shortlist skip?
- **6c:** What does a single persistent "megakernel" decode step save compared with separate kernel launches, CUDA graphs and PyTorch?
- **6d:** Can a CPU drafter run from cache without stealing GPU memory bandwidth?

## Code

| file | what |
|---|---|
| `export_ref.py` | Exports a Part-3 checkpoint (ternary trits + scale, BF16 head). Produces reference logits from a plain PyTorch fp32 KV-cache decode loop. Times PyTorch eager decode. |
| `p6mk.cu` | The whole decode step in CUDA. It has three execution modes: one cooperative persistent megakernel, the same stages as 43 separate launches, and those launches captured in a CUDA graph. Weights can be 2-bit ternary (`T2`), int8 ternary (`I8`) or dense BF16. Optional L2 access-policy window (persisting L2). Includes a DRAM bandwidth "hog" kernel and tests for speed, `alternate`, `concurrent`, `synccost` and `ncu`. |
| `cpu_drafter.c` | The same model on the CPU: 2-bit ternary + int8 activations with NEON `SDOT`, int8 head, pthreads pinned to chosen cores with a fixed row slice per thread. Also has a DRAM-streaming comparison job. |
| `gpu_bw.cu` | GPU DRAM read-bandwidth probe used for the interference test. |
| `vocab_shortlist.py` | 6b study on an open 151,936-token-vocab model. |
| `p6guard.sh`, `run_all.sh` | Safety guard; the commands behind every number below. |
| `results/` | Raw JSON/CSV outputs. |

Tools used: `nvcc` 13.0 (`-arch=sm_121`), cooperative groups `grid.sync()`, `__dp4a`, Nsight Compute (`ncu`) for L2 hit rates, Linux `perf` (Arm PMU) for CPU cache counters, PyTorch 2.14 cu130 for references.

## 6c: megakernel

**What runs in the kernel.** One cooperative launch with 48 blocks (one per SM, 512 threads each) runs every stage of every decode step without returning to the host:

- embedding
- per layer: RMSNorm, 8-bit activation quantisation, qkv, attention over an fp32 KV cache in global memory, o-proj + residual, RMSNorm, fc1 + GELU, fc2 + residual
- final norm, tied BF16 head, global argmax, choosing the next token (prompt or argmax) and embedding it

It loops over N tokens (greedy) inside one launch, with 42 grid barriers per token. The "separate launches" and "graph" modes run *identical* stage code, one kernel per stage (43 launches per token). Every mode also chains tokens on the device, so the comparison isolates launch and boundary cost.

**Correctness.** All three modes produce the same 128 greedy tokens as the PyTorch fp32 reference: 128/128 for B in T2, I8 and BF16, and for C in BF16. Max |logit difference| is 0.11 on logits up to 20.9 for ternary, and 0.04 for BF16. C-T2 matches for 56 tokens, then picks the other side of a near-tie. Logits differ by at most 0.14 up to that point, which is consistent with the order of fp32 summation and 8-bit rounding at .5 boundaries.

**Per-token latency, batch 1** (median of 5 runs of 128 tokens from position 0, µs/token; tokens/s in brackets):

| model / weights | megakernel | CUDA graph | 43 separate launches | PyTorch eager (fp32) |
|---|---|---|---|---|
| B T2 (12.6 MB, fits L2) | **150-160 (6.3-6.6k)** | 165-173 | 245-251 | 2,026 (bf16: 2,126) |
| B I8 (27.1 MB) | 255 (209 pinned) | 275 (228) | 351 (309) | n/a |
| B BF16 (46.4 MB) | 383 (312 pinned) | 400 (329) | 475 (408) | n/a |
| C T2 (10.5 MB) | **271 (3.7k)** | 300-303 | 475 | 3,961 |
| C BF16 (44.9 MB) | 497 (427 pinned) | 532 (459) | 689 (608) | n/a |

**Where the time goes (B T2).**

- A launch boundary costs about **2.2 µs** per kernel as separate launches ((247−150)/43) and about **0.35 µs** inside a CUDA graph. Part 1 measured 2.0 µs and 0.7 µs with empty kernels.
- Launch gaps are therefore **~39%** of the separate-launch step time and **~9%** of the graphed step time.
- A cooperative-groups grid barrier costs **0.63 µs** at 8-96 blocks. A hand-rolled atomic barrier was slower (1.08 µs). The 42 barriers per token are ~26 µs, ~17% of the megakernel step.
- The remaining ~125 µs is ~3 µs per stage. That is a chain of dependent L2 round trips: L2 hit latency is 110-141 ns (Part 1), block reductions are needed for norm and quantisation, then a warp-per-row GEMV. Bandwidth is not the limit.
- Fewer blocks make it slower (8 blocks: 295 µs; 24 blocks: 198 µs).

**Full or reduced?** This is a **full megakernel** for the tiny model: all layers, attention, MLP, norms, head, sampling (argmax) and next-token embed, looping over many tokens in one launch. It is not fused across stage boundaries, and it does not overlap the next layer's weight loads with the current stage the way the Hazy Research "No Bubbles" Llama-1B megakernel does (an on-GPU instruction interpreter with paged shared memory, May 2025). It also has no compiler like Mirage Persistent Kernel (MPK, mirage-project, 2025). Both are the obvious next steps.

**Cache residency (ncu, B, after a 6 GB DRAM stream, 4 draft tokens):**

| weights | L2 hit, no pin | L2 hit, pinned |
|---|---|---|
| T2 (12.6 MB) | 84% | 82% |
| I8 (27.1 MB) | 35% | 51% |

The T2 program and weights stay L2-resident from the second token on. The first token after a large stream is cold, with or without pinning (see 6a).

## 6a: tiny drafter pinned in GPU L2

The window was set with `cudaLimitPersistingL2CacheSize` plus a stream (and graph-node) `accessPolicyWindow` covering the weight arena (`hitProp=Persisting`, `missProp=Streaming`). GB10 reports `persistingL2CacheMaxSize` = **18 MiB** (75% of L2) and a maximum window of 128 MiB. For arenas larger than 18 MiB, hitRatio = 18 MiB / arena.

1. **Steady state.**
   - Pinning does nothing when the drafter already fits L2: B T2 150 → 149 µs.
   - It helps when the drafter is a bit larger than L2: I8 −18%, BF16 −18% (B), BF16 −14% (C).
   - ncu shows I8's L2 hit rate rising from 35% to 51%. The persisting carve-out acts as a **thrash guard**: plain LRU on a 27 MB loop misses almost everything.
2. **Alternating with "verify" traffic.** This is the realistic speculative pattern: the big model streams ~6 GB (one verify-sized pass), then the drafter runs 4 tokens. Results are µs/draft token, warm → right after the stream:

   | B weights | no pin | pinned |
   |---|---|---|
   | T2 | 171 → 191 (+12%) | 164 → 183 (+11%) |
   | I8 | 279 → 287 | 230 → 244 |
   | BF16 | 404 → 404 | 334 → 344 |

   **The persisting window did not protect the drafter against a 6 GB stream on GB10.** The first post-verify token reloads the weights whether pinned or not (ncu: same hit rate). The penalty is small in absolute terms: ~20 µs per draft token, ~80 µs per 4-token burst.
3. **Concurrent with a DRAM hog on other SMs.** The hog runs 8 or 16 blocks; the drafter runs 48 blocks.

   | hog | hog GB/s (no pin / pin) | draft µs/token, no pin | draft µs/token, pinned |
   |---|---|---|---|
   | none | n/a | 167 | 163 |
   | 8 blocks | 115 / 123 | 333 | **234** |
   | 16 blocks | 154 / 168 | 488 | **368** |

   - Here pinning *does* help (−25 to −30%), and the hog gets slightly more bandwidth because the drafter misses less.
   - The drafter still slows 1.4-2.9x. Part of that is SM sharing: the megakernel's grid barriers wait for the slowest block, and some blocks share an SM with the hog.
   - With a 48-block hog the GPU did not co-schedule the two at all. The cooperative drafter waited ~150 ms for the hog to finish. A concurrent GPU drafter therefore needs SM partitioning (green contexts / MPS), not just L2 pinning.

**Draft speed:** ~6.0-6.6k tokens/s for the 19M-weight ternary model, i.e. 0.6-0.7 ms for a 4-token draft.

## 6b: vocabulary shortlist output head

**Setup.**

- Model: Qwen2.5-1.5B (vocab 151,936, tied head 151,936 x 1,536), greedy argmax.
- Test text: 49,152 positions each of Wikipedia (wikitext-2 test), instruction/chat (last 3,000 dolly-15k records) and Python (CPython stdlib, odd files). Context chunks are 1,024 tokens.
- Shortlists: the N most frequent tokens from a disjoint calibration split (wikitext-2 train, the other dolly records, even stdlib files). The "+ctx" variant also includes every token already in the context.

**Share of positions whose full-head argmax is inside the shortlist:**

| N | wiki | chat | code | wiki +ctx | chat +ctx | code +ctx | avg +ctx size |
|---|---|---|---|---|---|---|---|
| 2,048 | 82.7% | 76.1% | 73.6% | 90.4% | 85.9% | 91.0% | ~2.1k |
| 4,096 | 88.4% | 82.1% | 77.7% | 93.3% | 89.6% | 92.6% | ~4.2k |
| 8,192 | 93.0% | 87.8% | 82.9% | **95.9%** | **92.9%** | **94.4%** | ~8.2k |
| 16,384 | 96.9% | 93.0% | 87.5% | 98.2% | 95.9% | 96.0% | ~16.4k |
| 32,768 | 99.2% | 97.4% | 93.0% | 99.5% | 98.3% | 97.9% | ~32.8k |

The true next token is in the set slightly less often (e.g. 92.8 / 89.6 / 91.5% at 8k+ctx). Context tokens matter most for code: identifiers raise it from 83% to 94% at 8k.

**Fallback policies.**

- **Heuristic** (accept the shortlist argmax if its shortlist-softmax probability exceeds τ, otherwise read the full head). At 8k+ctx and τ=0.9 the silent-error rate is **0.23% / 0.45% / 0.35%** (wiki/chat/code), but the full head is still needed **80% / 77% / 56%** of the time. At τ=0.5: errors 1.0-2.0%, fallback 26-52%. This is not useful as an *exact* method.
- **Certified exact** (k-means the 151,936 rows offline into 1,024 or 4,096 clusters; bound h·w ≤ h·c + |h|·r; open only clusters whose bound beats the shortlist max). **Failed.** In 1,536 dimensions the cluster radii (median 0.68-0.88) are almost as large as the row norms (median 1.03), so the bound opens essentially every cluster: 152.6k-154.5k rows read, *more* than the full head. Exactness for verify needs a tighter bound or a different structure (product quantisation, a learned "out-of-shortlist" detector with a verified fallback).
- **Where it is safe:** inside a *drafter*. A wrong draft only costs acceptance, never correctness. An 8k+ctx shortlist changes the draft argmax on ~4-7% of positions.

**Bytes and an L2 cliff** (batch-1 head GEMV, BF16, d=1,536, torch):

| rows | MB | µs | effective GB/s |
|---|---|---|---|
| 151,936 (full) | 467 | 2,499 | 187 |
| 2,048 | 6.3 | 10 | ~610 |
| 4,096 | 12.6 | **14** | **~870 (L2-resident)** |
| 8,192 | 25.2 | 110 | 229 (just over 24 MiB L2, back to DRAM speed) |
| 16,384 | 50.3 | 246 | 205 |

## 6d: CPU-cache drafter and CPU/GPU bandwidth interference

**Setup.** The B model runs entirely on the CPU: 4.8 MB of 2-bit weights and a 3.7 MB int8 head. With 5 threads each thread's slice is ~1.7 MB, sized for its own 2 MiB L2.

**Speed** (128 greedy tokens, µs/token):

| cores | B | C |
|---|---|---|
| 1 X925 | 636 (1.6k tok/s) | n/a |
| 2 X925 | 332 | n/a |
| **5 X925 (one cluster)** | **156 (6.4k tok/s)** | 203 |
| 10 X925 (both clusters) | 119-124 (8.1-8.4k tok/s) | 197 |
| 5 A725 | 403 | n/a |

- Five X925 cores match the GPU megakernel (150-160 µs).
- The int8 head makes greedy B diverge from the fp32 reference at token 21 (logit difference ≤0.16 before that). C matches 128/128.

**Cache residency** (`perf stat`, X925 PMU, 5 threads, 768 tokens + model load):

- `ll_cache_miss_rd` is 366k lines, i.e. ≤ 30 KB of DRAM demand reads per token, against 8.5 MB of weights touched per token.
- `l2d_cache_refill` is ~5.4 MB/token, so the slices do not stay fully in private L2. They are refilled from the cluster L3 instead of DRAM.
- Caveat: calibrating against a DRAM-streaming job shows `ll_cache_miss_rd` undercounts prefetch traffic by ~6x, so the honest bound is "well under 0.2 MB/token from DRAM". The interference test below is the stronger evidence.

**Interference** (GPU streaming 4 GB with 96 blocks; CPU job pinned to X925 cores):

| CPU job | GPU read GB/s | change | CPU job rate alone → with GPU hog |
|---|---|---|---|
| none | 231.3 | n/a | n/a |
| drafter, 5 threads | **231.2** | **0%** | 6,487 → 6,533 tok/s |
| drafter, 10 threads | 221.3 | −4% | 8,514 → 8,161 tok/s |
| DRAM stream, 5 threads | 211.0 | −9% | 48.9 → 28.4 GB/s |
| DRAM stream, 10 threads | 173.5 | −25% | 115.9 → 73.8 GB/s |

A cache-resident CPU drafter on one X925 cluster is effectively **free** for the GPU's memory bandwidth, and the GPU does not slow it down either. A CPU job of similar size that streams from DRAM costs the GPU 9-25%.

## What it implies for a DeepSeek-class speculative setup (modelled)

**Baseline** from our earlier teardown of a GB10 inference engine serving a DeepSeek-class MoE over two Sparks:

- ~44 ms per verify round and ~3.6 tokens accepted per round (~80 tok/s)
- an on-GPU MTP drafter at ~3.5-4 ms per draft pass, in CUDA graphs
- ~8-12 ms per round not explained by weight bytes: launch gaps of ~1,000+ small kernels, the host round loop, sampling, graph misses

| idea | modelled effect per round | tok/s (from ~80) | confidence |
|---|---|---|---|
| Megakernel / persistent verify | Our measured gap is 0.35 µs/kernel graphed and 2.2 µs eager. 1,000-2,000 kernels → **0.4-1.4 ms graphed, 2-4 ms ungraphed**. Launch gaps alone therefore explain only a minority of the 8-12 ms. The rest is the host loop and device-host syncs, which a persistent kernel can also absorb by doing accept/sample/next-input on the device, as ours does with argmax + embed. | 1-3 ms saved: +2-7%. All 8-12 ms removed (upper bound): 3.6/32-36 ms ≈ 100-112 (+25-40%) | medium for the gap part, low for the upper bound |
| Draft on CPU cache in parallel with verify | The MTP draft pass (~3.5 ms) leaves the GPU critical path. 6d shows zero bandwidth cost at 5 threads. *Only if* a CPU-sized drafter (≤ ~10 MB, cache-resident) gets similar acceptance. | 3.6/40.5 ms ≈ 89 (+11%) | low: acceptance untested; our TinyStories models are not aligned to such a target |
| Tiny L2-resident GPU drafter instead of MTP | 4 drafts ≈ 0.7 ms (6a) + ~0.1 ms cold-L2 penalty, vs ~3.5 ms. Break-even needs ≥ 3.6 × (40.5+0.8)/44 ≈ **3.4 accepted tokens/round** (~94% of the MTP head's acceptance). | ≈ break-even unless acceptance holds | low |
| Vocab shortlist in the drafter's head | Full head 129,280 x 5,120 at 6 bit ≈ 496 MB (≈248 MB/rank in TP2, ~1.1 ms at ~230 GB/s). An 8k+ctx shortlist is ~31 MB (16 MB/rank, under the L2 cliff), ~4-7% of draft argmaxes changed. | up to ~1 ms per draft pass if the drafter reads the full head: +2% | medium |
| Vocab shortlist in verify | Not exact with any fallback rule we tried. The certified cluster bound failed; the heuristic keeps 0.2-0.5% silent errors and still falls back 56-80% of the time. | n/a | do not use as is |

Overall: the cache tricks are each worth a few percent on a bandwidth-bound DeepSeek-class round. The large lever is the 8-12 ms of host loop and overhead. A persistent/megakernel-style verify that also keeps sampling and acceptance on the GPU is the direction this pilot supports. Pinning a small GPU drafter in L2 is not, because the persisting window does not survive a verify-sized stream on GB10.

## Honest limits

- One GB10, one session, default clocks. Medians of 3-5 repetitions; no confidence intervals.
- Tiny models (19M linear weights, vocab 8k, context ≤ 256). The megakernel is latency-bound in ways a 1B+ model would not be.
- The megakernel does not prefetch or overlap across stages. A "No Bubbles"-style design would be faster, so our mega-vs-graph gap (~9%) is a lower bound on what persistence buys.
- The "verify" here is a synthetic DRAM stream (`__ldcg` reads of 2 GB x 3), not a real MoE forward. Concurrent-hog results mix DRAM contention with SM sharing.
- The CPU drafter uses an int8 head, so it is not bit-exact with the GPU version. CPU perf counters undercount prefetches.
- 6b uses one 1.5B model and greedy argmax. Sampling at T>0, DeepSeek's own vocabulary and longer contexts are untested. Frequency lists come from the same three source types as the test text, from disjoint splits.
- DeepSeek-class numbers are arithmetic on earlier measurements, not runs.

## Future work

- Megakernel v2: instruction-queue design with weight prefetch into shared memory across stage boundaries ("No Bubbles"), or generate it with Mirage MPK. Then a persistent *verify* step for a real MoE layer stack with on-device accept/sample.
- SM-partitioned concurrent drafting (green contexts / MPS) so a GPU drafter can run beside verify without the co-scheduling stall seen with a 48-block hog.
- Train a drafter on target-model outputs at CPU-cache size (≤ ~10 MB ternary) and measure real acceptance against a large target. Pipeline it on the X925 cluster during verify, handing drafts over through unified memory.
- Other CPU-cache-resident helpers: a copy-drafter n-gram/suffix index, a router/expert-prefetch predictor that issues SSD reads for Part 5, and sampling / top-p on CPU.
- GPU-cache-resident helpers: the router/index + prefetch predictor (Part 5), cache-resident codebooks for quantised weights, a hot recent KV slice, and a shortlist head ≤ ~4k rows to stay under the L2 cliff.
- Exact shortlist: tighter bounds (PQ / per-dimension interval bounds), or a learned out-of-shortlist detector with measured recall plus verified fallback.

## Prior art

- B. Spector, J. Juravsky et al., "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B", Hazy Research blog, 27 May 2025.
- Mirage Persistent Kernel (MPK): "Compiling LLMs into a MegaKernel", github.com/mirage-project/mirage, 2025.
- BitNet b1.58 / bitnet.cpp for ternary weights with int8 activations (the Part-3 training recipe).
