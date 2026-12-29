# Part 5a, pilot, draft: index in RAM, knowledge table on SSD

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark (GB10, 121 GB LPDDR5X shared by CPU and GPU, internal 1 TB PCIe 4.0 x4 NVMe with APST disabled, CUDA 13.0, PyTorch 2.14), **one seed per model** unless stated. Everything below is measured unless marked *estimate*.

Question: if a model keeps a small **index** (query projection + keys) in fast memory and its large **knowledge table** (value rows) on the SSD, how well does it train, how many bytes per token does the SSD have to deliver, and how fast does it decode? How does that compare with offloading chunky MoE experts?

## Models

Same TinyStories setup as Part 3 (`small-models/`): 8,192-token BPE, context 256, batch 128, 130 M training tokens, AdamW (0.9, 0.95), peak LR 1e-3, 2% warm-up, cosine to 10%, weight decay 0.1 on linear layers, BF16 autocast, same validation slice (24 x 128 x 256 tokens).

| model | what | trainable params | per-token FFN/memory MACs per layer |
|---|---|---|---|
| **A** (Part 3) | 8 layers, d=448, 7 heads, dense 4x GELU FFN in every layer | 19.3 M linear + 3.8 M emb/norm | FFN 1.61 M |
| **A2** (this part) | identical to A, re-run here with another seed (1235) as a same-machine baseline | same | same |
| **M1M** | A with the FFN of layers 2 and 5 replaced by a **product-key memory layer** (Lample et al. 2019; the layer used in "Memory Layers at Scale", 2024): 4 heads, 2 x 1,024 sub-keys of dim 128 per head -> **1,048,576 value rows of d=448** per layer, top-32 rows per head (128 rows per token per layer) | 17.0 M linear + 2.1 M sub-keys + **939.5 M value-table** params + 3.8 M emb/norm | PKM 1.56 M (matched) |

The memory layer: `q = W_q x` (448 -> 4 x 256), each half of each head scored against 1,024 sub-keys, top-32 of each half, top-32 of the 32 x 32 sums -> 32 row ids + softmax weights per head; output = weighted sum of the selected BF16 value rows (`embedding_bag`). The **index** is `W_q` + sub-keys; the **table** is the value rows.

## Quality at equal tokens and matched FLOPs

| model | final val loss | ppl | train throughput (alone on the Spark) |
|---|---|---|---|
| A (Part 3, seed 1234, other Spark) | 1.6207 | 5.06 | 55 k tok/s (shared the Spark with another run) |
| A2 (seed 1235, this Spark) | **1.6250** | 5.08 | 183 k tok/s |
| **M1M** (seed 1234) | **1.6111** | 5.01 | 47 k tok/s |

M1M is ahead of A by 0.007-0.010 nats at every checkpoint from 16 M tokens on (`results/M1M_log.jsonl` vs `results/A_part3_log.jsonl`). The two dense seeds differ by 0.004 (1.6207 vs 1.6250). M1M is 0.010 below A and 0.014 below A2, so the gap is larger than this (two-point) seed spread. It is still a single memory-layer seed, and the effect is small: about 0.6-0.9% lower loss.

**Equal compute is only true in FLOPs, not in wall-clock.** The memory layers do the same multiply-adds per token as the FFNs they replace, but training them is gather/scatter and optimiser-bound: AdamW keeps FP32 weights and two moments for 940 M table parameters (~11 GB) and updates all of them every step. On this Spark M1M trained at 47 k tok/s against 183 k tok/s for the dense A2 (2,745 s vs 711 s of training time, ~3.9x). Peak GPU memory 19.3 GiB. In equal wall-clock, the dense model could have seen ~3.9x more tokens. We did not run that comparison. Part 3's A, at 55 M tokens, was already below 1.85, and the dense curve was still falling at 130 M, so at equal wall-clock the dense model would very likely win at this tiny scale.

Samples are fluent TinyStories text (`results/M1M_summary.json`).

**Table usage is skewed** (6 validation batches, 25 M row lookups per layer): layer 2 touched 42% of its rows, and the top 1% / 10% of rows took 38% / 87% of lookups; layer 5 touched 35%, top 1% / 10% took 47% / 92%. This is what makes a RAM cache in front of the SSD attractive (see below).

## Tiering: sizes

| item | per memory layer | both layers | where it lives in the test |
|---|---|---|---|
| index: `W_q` (BF16) | 0.92 MB | 1.8 MB | GPU |
| index: sub-keys (BF16 / FP32) | 2.1 / 4.2 MB | 4.2 / 8.4 MB | GPU (FP32) |
| **index total (BF16)** | **3.0 MB** | **6.0 MB** | |
| value table (BF16, 896-byte rows) | 940 MB | 1.88 GB | GPU / host RAM / SSD file |
| table file on SSD (4 rows per 4 KiB page, page-aligned) | 1 GiB | 2 GiB | |
| rest of the model (attention, FFNs, embeddings, BF16) | | 41.5 MB | GPU |

Does the hot index fit in cache? The 6 MB BF16 index for both layers fits in the CPU L3 (24 MiB in total over two clusters) and in the GPU L2 (24 MiB). It does not fit in one core's private L2 (`lscpu`: 512 KiB-2 MiB per core, 25 MiB summed over 20 cores). The index is about 0.3% of the table size.

## Tiering: per-token cost of each step (one memory layer, measured)

| step | cost per token per layer |
|---|---|
| index lookup on the GPU, batch 1 (q-proj, 2 x 1,024 scores x 4 heads, three top-k) | **96 us** (116 us including the copy of the ids to the host). Launch-bound: ~10 small kernels. |
| same, batch 32 (per step, so ~5 us per token) | 164 us per step |
| index lookup on the CPU, PyTorch, 4 threads, index warm in cache / after a 256 MiB cache flush | 0.76 / 1.23 ms (BF16); 0.87 / 1.30 ms (FP32) |
| same, 1 thread | 1.6 / 2.5 ms (BF16); 2.4 / 3.1 ms (FP32) |
| fetch the 128 selected rows from **host RAM** | **21 us** |
| fetch the 128 selected rows from the **SSD**, `O_DIRECT`, 16 threads | **1.14 ms** (1 thread 5.9 ms, 4 threads 1.8 ms, 64 threads 1.4 ms) |

The CPU lookup times are dominated by PyTorch per-op overhead, not by memory: the work is ~2 M multiply-adds. A cache flush adds 0.45-0.9 ms, which is the cost of pulling the index back from DRAM. A tuned CPU kernel (NEON, as in Part 6's CPU drafter) would be needed before calling a CPU index viable; we did not write one.

**Conclusion of the tiering test:** with the index on the GPU, the SSD fetch costs about **12x** the index lookup and about **55x** a RAM fetch. The index is not the bottleneck. The SSD is.

## Decode speed: table on GPU vs RAM vs SSD

Greedy decode with a KV cache: 16-token prompts plus 200 new tokens (215 steps). Batch 1 (one stream) and batch 32 (32 streams). The rest of the model is always on the GPU. "SSD direct" sends every lookup to the SSD (`O_DIRECT`, one 4 KiB page per row, 16 threads). "SSD cold" uses buffered `pread` with readahead off after `drop_caches`, so first touches come from the SSD and later repeats hit the page cache. Bytes from SSD are counted from `/sys/block/nvme0n1/stat`.

| table location | batch | tok/s | ms per step | SSD bytes per token | page cache holding table after run |
|---|---|---|---|---|---|
| GPU memory | 1 | **1,205** | 0.83 | 0 | n/a |
| host RAM | 1 | **967** | 1.03 | 0 | n/a |
| SSD direct | 1 | **137** | 7.29 (4.0 fetch) | **1.05 MB** | n/a |
| SSD cold (page cache) | 1 | **120** | 8.34 (3.6 fetch) | 0.61 MB | 121 MB |
| GPU memory | 32 | **26,300** | 1.22 | 0 | n/a |
| host RAM | 32 | **9,880** | 3.24 | 0 | n/a |
| SSD direct | 32 | **786** | 40.7 (36.8 fetch) | **0.98 MB** | n/a |
| SSD cold (page cache) | 32 | **2,460** | 13.0 (7.9 fetch) | 0.12 MB | 793 MB (37% of the table) |

SSD direct at batch 1 by I/O thread count: 1 thread 68 tok/s, 4 threads 181, 16 threads 137, 64 threads 195. The 16-thread run in this sweep was the first SSD run after the drive had been idle, and its ordering is not monotonic. Treat these numbers as +/-30%.

**Exactness.** Every RAM/SSD decode produced exactly the same tokens as the GPU-resident run. Teacher-forced validation loss on 64 x 256 tokens was bit-identical for GPU vs SSD direct (1.55500). Moving the table to the SSD changes speed only, not quality.

**Bytes per token.** A token selects 2 layers x 4 heads x 32 = 256 rows = 229 KB of useful BF16 data. Rows are 896 bytes, but the SSD is read in 4 KiB pages, so the SSD delivers ~1.05 MB per token: **4.6x read amplification**. At batch 32, only 7% of rows are shared between streams in the same step (238 unique of 256 per token), so batching hardly reduces SSD traffic. The page cache does reduce it: the skew means repeats are common (0.12 MB per token after 6,880 tokens).

SSD direct is **IOPS-bound**. At batch 32 that is ~7,600 4 KiB reads per step in 36.8 ms, about 207 k IOPS. The fetch is 128 small reads per layer per token, so bandwidth is not the limit.

## Comparison with a chunky-MoE offload (I/O only)

For the same table files, each was cut into 3 MiB "experts" (one d=448 FFN in BF16 is 3.06 MB). Each token picks one expert per memory layer, which costs about the same FLOPs as the memory layer. Expert ids are **uniform random**, which is the worst case for caching. Reads use `O_DIRECT` in 1 MiB requests with 16 threads. Only I/O was measured; no expert compute.

| | batch | SSD bytes per token | I/O ms per step | I/O-only tok/s | SSD throughput |
|---|---|---|---|---|---|
| chunky MoE, top-1 of 3 MiB experts | 1 | 6.3 MB | 2.6 | 380 | 2.4 GB/s |
| **memory table, 128 rows/layer** | 1 | **1.05 MB** | 4.0 | ~250 (I/O only; 137 end-to-end) | 0.26 GB/s |
| chunky MoE | 32 | 6.0 MB (30.6 distinct experts per layer per step) | 29.2 | 1,096 | 6.6 GB/s |
| **memory table** | 32 | **0.98 MB** | 36.8 | ~870 (I/O only; 786 end-to-end) | 0.83 GB/s |

The memory table reads **~6x fewer bytes per token** than chunky experts. On this drive that does not make it faster. Its reads are small and random, so it hits the IOPS limit, while 1 MiB expert reads run close to sequential bandwidth. At equal I/O time the two designs are about level. The MoE is slightly ahead when the cache is cold, and that is with random expert choice; real routers are more cacheable.

## Verdict

- **Training: positive, small.** A memory table with ~940 M extra (sparse) parameters, swapped into 2 of 8 FFN slots at matched FLOPs, slightly beat the dense baseline at equal tokens (130 M) and matched FLOPs (1.611 vs 1.621/1.625). Single seed per model; see the A/A2 spread above. It cost ~3.9x the wall-clock time to train on this Spark, because of the optimiser and scatter work on the huge table.
- **Serving from SSD: works and is exact, but slow when it is the only tier.** With the table read straight from the SSD, decode is ~9x slower than with the table in RAM at batch 1 (137 vs 967 tok/s) and ~12x slower at batch 32. The SSD is the bottleneck. The index lookup costs ~1/12 of the SSD fetch.
- **The table only makes sense on SSD with a RAM cache in front of it.** Lookups are very skewed (top 10% of rows take 87-92% of hits). *Estimate, not measured:* a RAM cache of ~10% of the table (~190 MB here) would cut SSD reads by ~90% and bring batch-1 decode close to the RAM number. The buffered "SSD cold" runs show this starting to happen: page-cache hits cut SSD bytes per token from 0.98 MB to 0.12 MB at batch 32.
- **Against chunky MoE offload:** ~6x fewer bytes per token, but not faster on this NVMe, because small random reads hit the IOPS limit. Row size matters a lot. At d=448 a row is 896 bytes, under a quarter of a page. At the d=4096-7168 of a large model, a row is 8-14 KB (2-4 pages), so amplification would disappear and the reads would get closer to bandwidth-bound. *Estimate.*
- **Index in cache: yes.** The whole index is 3 MB per layer (BF16) and fits in GPU L2 or CPU L3. It is cheap next to any SSD access.

Not done (single session, ~1 h training budget): more seeds, the smaller (65 k-row) table ablation (started, stopped to stay inside the budget), a measured RAM-cache-plus-SSD tier, io_uring/batched submission, a NEON CPU index kernel, and a larger d where rows fill whole pages.

## Files

| file | what |
|---|---|
| `train_mem.py` | Part 3's trainer with an optional product-key memory layer (`--mem_layers ""` = dense baseline) |
| `serve_bench.py` | exports the value table to page-aligned files and runs decode with the table on GPU / RAM / SSD (direct and buffered-cold); exactness checks; chunky-MoE I/O equivalent |
| `index_bench.py` | tiering test: index lookup cost on CPU (warm vs flushed cache) and GPU vs row fetch from RAM / SSD |
| `fetch.c` | `pread` row fetcher (OpenMP, optional `O_DIRECT`), 1 MiB chunk fetcher, `mincore` page-cache residency |
| `guard.sh` | safety guard: `guard.sh <unit-prefix> <log>` stops the runs if memory or disk runs low or a large LLM server container (`LLM_SERVER_PATTERN`) starts |
| `results/` | summaries, training logs, serving and index JSON |

Build: `gcc -O2 -fopenmp -shared -fPIC -o libfetch.so fetch.c`. Page cache dropped with `sync; echo 1 > /proc/sys/vm/drop_caches` (root).

---

# Part 5c, pilot, draft: a measured RAM cache in front of the SSD table

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, one seed. Everything is measured unless marked *estimate*. **Superseded in part by Part 5d below.** The model used here was under-trained, and its cache hit rates are too optimistic for a fully trained table. Part 5a only *estimated* what a RAM cache would do. This part builds one and measures it.

## What changed from 5a, and the main caveat

The 5a checkpoint and table had already been deleted, so the memory model **M1M was re-trained** with the same code and seed but a 52 M-token budget (cosine schedule over 52 M tokens, `train_mem.py --tokens 52002816`, 31 min, sharing the GPU with Part 3b for part of the time). It ended at **val loss 1.977**. The 5a run passed 52 M tokens at 1.863, so this model is clearly weaker. Its table use is also much narrower. On the validation slice, layer 2 touched **4.8%** of its rows and layer 5 touched **16%**, against 42% and 35% in 5a. The top 1% of rows took 94% and 72% of lookups (`results/M1M_52M_summary.json`). On 65 k tokens of train-split text it was 4.0% / 12.8% touched (`results/cache_results.json`). The short run seems to leave most of the table unused.

**That flatters any cache.** So every cache size was also run on a **synthetic trace** that is broader than this model and matched as closely as possible to the 5a skew (see below). Read the two together: the real-model numbers show what the code path can do, and the synthetic numbers are the conservative case.

## Setup

- **Cache** (`cache.c`): a C cache per memory layer that sits in front of the table file. Every SSD read is `O_DIRECT`, one 4 KiB page each, with 16 threads, so the OS page cache never serves a row. Page cache was dropped (`drop_caches`) before every timed run. SSD bytes are counted two ways: pages the cache read (×4 KiB, reported below) and `/sys/block/.../stat` (which also includes unrelated system reads, ~50 kB/token at batch 1 after a cache drop).
- **Cache size**: 1%, 5%, 10% and 25% of the rows (or pages) of each layer. 1% = 9.4 MB of rows per layer, 19 MB for both layers. 25% = 470 MB for both.
- **Policies**: **LRU** (misses are inserted and the least recently used entry is evicted; warmed first with 32 × 200 decode tokens from **train-split** prompts) and **pinned** (a fixed set: the most frequently used rows or pages in a profile of 256 × 256 **train-split** tokens). Test prompts are from the validation split, so the profile and the test do not overlap.
- **Granularity / layout**: *row* = cache individual 896-byte rows, original layout. *page* = cache whole 4 KiB pages; the other three rows of the page come along. Page caching was run on three file layouts: *orig* (row r at position r), *freq* (rows re-packed by profiled frequency, so the hottest four share a page) and *coacc* (greedy: the hottest unplaced row opens a page and its most frequently co-selected partners, same token and same head, fill it).
- **Decode**: as 5a, greedy with KV cache. Batch 1 = 4 prompts × 215 steps, one after another. Batch 32 = 32 prompts × 215 steps. Everything except the value table stays on the GPU.

## Results: real model (retrained M1M)

Counted SSD bytes per token; tok/s end-to-end. Batch-1 tok/s are ±15% (860 tokens per run).

| RAM cache (both layers) | policy, granularity | batch 1 tok/s | batch 1 SSD kB/token | batch 32 tok/s | batch 32 SSD kB/token | batch 32 hit rate |
|---|---|---|---|---|---|---|
| none | | **115** | **1,032** | **881** | **731** | 0 |
| 1% (19 MB) | LRU, row | 220 | 175 | 2,138 | 194 | 74% |
| 1% | pinned, row | 212 | 158 | 2,536 | 159 | 79% |
| 1% (21 MB) | pinned, page, *orig* layout | 146 | 403 | 1,520 | 380 | 50% |
| 1% | pinned, page, *freq* layout | 167 | 157 | 2,363 | 153 | 79% |
| 5% (94 MB) | LRU, row | 304 | 17 | 5,140 | 14 | 98.2% |
| 5% | pinned, row | 295 | 16 | 4,290 | 16 | 97.9% |
| 10% (188 MB) | LRU, row | 286 | 16 | 4,308 | 10 | 98.7% |
| 10% | pinned, row | 307 | 3 | 5,559 | 3 | 99.6% |
| 10% (215 MB) | pinned, page, *freq* layout | 327 | 3 | **7,323** | 3 | 99.6% |
| 25% (470 MB) | pinned, row | 315 | 2 | 7,271 | 2 | 99.8% |
| 100% in RAM, same cache code | | **396** | 0 | **7,382** | 0 | 100% |
| table in GPU memory | | **1,141** | 0 | **19,805** | 0 | |

All 74 cache/SSD decode runs (this table plus the rest in the source JSON) produced **exactly the same tokens** as the GPU-resident table. Teacher-forced validation loss on 64 × 256 tokens was bit-identical for the GPU table and for SSD + 10% LRU page cache on the co-access layout (1.908271 both).

Notes:

- **The cache works.** A RAM cache of 5% of the table (94 MB here) cut SSD bytes per token by ~60× (731 → 14 kB at batch 32). Batch-32 decode went from 881 to ~5,000 tok/s, about 0.7× of the whole table in RAM through the same code (7,382). At batch 1 it went from 115 to ~300 tok/s, against 396 with the whole table in RAM.
- **Beyond 5-10% it hardly matters** for this model, because its hot set is tiny. LRU at 10% and 25% stays at ~10-16 kB/token. Those are compulsory misses: rows first touched in the test that the 32 warm-up prompts never touched. A pinned set built from a larger profile avoids most of them (2-3 kB/token).
- **The RAM path itself is slow.** The cache code at 100% hits gives 396 tok/s at batch 1, against 967 in 5a with plain numpy gathers from RAM. The overhead is per-call: `np.unique`, an OpenMP region per layer and the LRU bookkeeping. It was not optimised. The GPU-resident table is 2.9× faster again at batch 1.
- **Page caching on the original layout is a bad idea at small sizes** (1%: 50% hit rate versus 79% for rows). A cached page mostly holds cold neighbours. Re-packing by frequency fixes this: page caching then matches row caching, and at 10% it was the fastest batch-32 configuration (7,323 tok/s). The difference between configurations at ≥5% is within run-to-run noise.

## Packing hot / co-accessed rows into the same 4 KiB page (no cache)

Useful data is 896 bytes per row. Batch 1 = 256 unique rows per token (229 kB), batch 32 = 187 unique rows per token (168 kB).

| table layout | batch 1 pages/token | batch 1 over-read | batch 1 tok/s | batch 32 pages/token | batch 32 over-read | batch 32 tok/s |
|---|---|---|---|---|---|---|
| original (5a) | 251.8 | **4.5×** | 130 | 178.4 | **4.35×** | 893 |
| by frequency | 240.6 | 4.3× | 137 | 124.7 | 3.0× | 1,205 |
| by co-access | 156.0 | **2.8×** | 135 | 103.5 | **2.5×** | **1,298** |

Co-access packing cut SSD pages per token by 38% (batch 1) and 42% (batch 32). Batch-32 decode with no cache got 45% faster. Batch 1 did not get faster: it is latency-bound (one round of 16 parallel reads per layer per token), not IOPS-bound. Caveat: the co-access layout was built from the same narrow model, whose hot rows are few and strongly correlated. With a table used as broadly as 5a's, the gain is likely smaller. *Not measured.* The synthetic trace has no co-access structure by construction, so it cannot test this.

## Cross-check: synthetic trace with 5a-like skew (I/O only)

`zipf_sim.py`: row ids drawn from a Zipf law over a random 40% of the rows (5a touched 35-42%), 4 heads × 32 distinct rows per layer per token, two layers, tokens independent. A pure Zipf law could not match 5a's "top 1% = 38-47%, top 10% = 87-92%" at the same time. The best fit (s = 0.84) gives top 1% = 50% and top 10% = 78%. Requiring 32 distinct rows per head flattens it further. So this trace is **less** concentrated than 5a at the 10% point: a conservative case. Same cache code and `O_DIRECT` reads; no model compute, so tok/s is the I/O-only ceiling.

| RAM cache | policy | batch 1 hit | batch 1 SSD kB/token | batch 32 hit | batch 32 SSD kB/token | batch 32 I/O-only tok/s |
|---|---|---|---|---|---|---|
| none | | 0 | 1,013 | 0 | 837 | 798 |
| 1% | LRU / pinned | 36% / 47% | 646 / 540 | 24% / 36% | 637 / 535 | 982 / 1,257 |
| 5% | LRU / pinned | 60% / 66% | 409 / 343 | 52% / 59% | 406 / 341 | 1,488 / 1,711 |
| 10% | LRU / pinned | 73% / 76% | 272 / 241 | 68% / 71% | 272 / 240 | 2,007 / 2,625 |
| 25% | LRU / pinned | 74% / 91% | 259 / 88 | 71% / 90% | 241 / 88 | 2,110 / 4,912 |

On this broader trace, a 10% cache removes ~71-76% of SSD reads (not the ~90% estimated in 5a) and makes batch-32 I/O ~3.3× faster. A 25% pinned cache gets to ~90% and ~6× faster. Batch-1 I/O-only speed stayed at 350-490 tok/s at every cache size: with tens of misses per token left, each token still pays at least one SSD round trip per layer. Pinned beat LRU everywhere. The pinned set here comes from the true distribution, so this is an upper bound for pinning. A real profile would be noisier.

## Verdict (5c)

- **A RAM tier in front of the SSD table: positive, measured, exact.** On the retrained model, 5% of the table in RAM (94 MB) removed ~98% of SSD traffic and brought batch-32 decode from 881 to ~5,000 tok/s (×5.8), within ~30% of the whole table in RAM through the same code. Every run was token-identical to the GPU-resident table.
- **How much cache you need depends on how broadly the model uses its table, and this retrained model uses it unusually narrowly.** On a synthetic trace with roughly 5a's breadth, 10% gives ~70-76% hits and ~3× less SSD traffic; ~25% is needed for ~90%. 5a's "10% cache cuts ~90% of reads" estimate holds only for the narrow model.
- **Pin, don't just LRU.** A frequency-pinned set from a train-split profile matched or beat LRU at every size on both traces. It also has no bookkeeping on the hit path.
- **Packing co-accessed rows into the same page** cut the 4.5× page over-read to 2.5-2.8× and made uncached batch-32 decode 45% faster. Frequency packing makes page-granular caching as good as row caching. Both results come from one narrow model.
- **Not done:** a re-train to 130 M tokens (the budget did not allow it), more seeds, io_uring, prefetching, an optimised hit path, and co-access packing on a broadly used table.

## Files (5c)

| file | what |
|---|---|
| `cache.c` | RAM cache (row- or page-granular, LRU or pinned) in front of an `O_DIRECT` table file with a row → position map (re-packed layouts) |
| `cache_bench.py` | profiles row use on train-split text, writes the three layouts, runs decode at every cache size / policy / layout at batch 1 and 32, checks exactness |
| `zipf_sim.py` | the synthetic-trace cross-check (I/O only) |
| `results/cache_results.json`, `results/zipf_results.json` | all runs |
| `results/M1M_52M_summary.json`, `results/M1M_52M_log.jsonl` | the 52 M-token retrain |

Build: `gcc -O2 -fopenmp -shared -fPIC -o libcache.so cache.c`.

---

# Part 5d, pilot, draft: the cache sweep again, on a fully trained memory model, plus a faster cache path

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, one seed. Everything is measured unless marked *estimate*. **This part corrects Part 5c.** 5c ran on a model re-trained for only 52 M tokens, which used its table very narrowly, and its cache numbers were too optimistic.

## Model

M1M was re-trained with the full 5a recipe: same code, config and seed, **130 M tokens** (`train_mem.py --name M1M --mem_layers 2,5`). It finished at **val loss 1.6150**, against 1.6111 in 5a, and passed 52 M tokens at 1.865 (5a: 1.863). For the first ~25 minutes it shared the GPU with the Part 3c run, so the average speed was 39.6 k tok/s (55 min of training). Results: `results/M1M_130M_5d_summary.json` and `_log.jsonl`.

Table use now looks like 5a's. In the 65 k-token train-split profile, layer 2 touched **34%** of its rows and layer 5 touched **30%**. 5c's model touched 4-13% on the same kind of profile. The top 1% / 5% / 10% / 25% of rows took 39 / 72 / 87 / 98.5% of lookups (layer 2) and 43 / 78 / 91 / 99.4% (layer 5). 5a measured "top 10% = 87-92%" on the validation slice.

## Setup

Same as 5c (`cache_bench_5d.py` is 5c's `cache_bench.py` plus the new path). Every SSD read is `O_DIRECT` with one 4 KiB page per read and 16 I/O threads. The page cache was dropped before every timed run. The pinned set comes from the train-split profile, and test prompts are from the validation split. Batch 1 = **8** prompts × 215 steps (5c used 4). Batch 32 = 32 prompts × 215 steps. "SSD kB/token" counts the pages the cache read. `/sys/block` stat agrees within ~30 kB/token, the background system reads.

Two code paths are measured on the same files and cache sets:

- **old code**: 5c's `cache.c` (LRU or pinned), with `np.unique` in Python and an OpenMP region for every copy.
- **new code**: `fastcache.c`, **pinned only**. It de-duplicates the ids in C in one O(n) pass (a per-row stamp array, rows kept in first-appearance order) and writes the inverse index itself, so there is no `np.unique` sort. A hit costs one lookup in a flat int32 row→slot array. There is no LRU bookkeeping and no per-call `malloc`. The ids come off the GPU into a preallocated pinned buffer. Hit rows are copied on one thread, or on 4 threads for calls with ≥1,024 unique rows. The I/O thread team only starts when there are misses. Its output is checked against numpy by `test_fastcache.py` (row and page mode, 0 / 10 / 100% cached).
- **ram-numpy**: 5a's host-RAM path (`np.unique` and a numpy gather from the whole table in RAM). This is the 967 tok/s reference from 5a.

## Results: cache size vs SSD traffic vs speed (pinned, row-granular, original layout)

Hit rates and SSD kB/token are the same for old and new code, because the same rows are pinned. Only speed differs.

| RAM cache (both layers) | hit rate (b1 / b32) | SSD kB/token (b1 / b32) | batch 1 tok/s, old → **new** | batch 32 tok/s, old → **new** |
|---|---|---|---|---|
| none | 0 | 1,033 / 947 | 141 → **225** | 727 → **784** |
| 1% (19 MB) | 41% / 39% | 614 / 587 | 132 → **345** | 1,048 → **1,192** |
| 5% (94 MB) | 75% / 75% | 257 / 242 | 187 → **533** | 1,961 → **2,231** |
| 10% (188 MB) | 88% / 89% | 122 / 110 | 199 → **644** | 3,146 → **3,111** |
| 25% (470 MB) | 98.1% / 98.3% | 20 / 17 | 276 → **793** | 4,104 → **8,578** |
| 100% (1.88 GB), same cache code | 100% | 0 | 337 → **980** | 10,165 → **11,829** |
| 5a numpy RAM path (whole table) | | 0 | **934** | **9,876** |
| table in GPU memory | | 0 | **1,151** | **19,428** |

Frequency-packed pages with page-granular caching (`freq-page`) gave the same hit rates as row caching at every size: 41 / 75 / 88 / 98%. The speeds were within run-to-run noise: new code 325 / 533 / 652 / 777 at batch 1 and 1,179 / 2,141 / 3,054 / 8,836 at batch 32. **Original-layout page caching is clearly worse** at every size, for example 69% vs 89% hits at 10% (batch 32). LRU (old code only) was within a few points of pinned on hit rate at 5-10% (for example 92% vs 88% at 10%, batch 1). It was well below pinned at 1% (30% vs 39%, batch 32). At 25% it reached only 95% on the original layout, against 98% pinned, because the warm-up leaves compulsory misses. All numbers are in `results/cache_results_5d.json`.

**Exactness.** All 96 RAM/SSD decode runs (old and new code, every size, policy and layout) produced exactly the same tokens as the GPU-resident table. Teacher-forced validation loss on 64 × 256 tokens was bit-identical for the GPU table, the old code (SSD + 10% LRU page cache, co-access layout) and the new code (SSD + 10% pinned page cache, freq layout): 1.549527 in all three.

### What changed from 5c (corrections)

| | 5c (52 M-token model) | **5d (130 M-token model, like 5a)** |
|---|---|---|
| 5% cache: hit rate, batch 32 | 98% | **75%** |
| 5% cache: SSD kB/token, batch 32 | 14-16 | **242** |
| 5% cache: batch-32 tok/s (old code) | ~4,300-5,100 | **1,961** |
| 10% cache: hit rate | 99.6% (pinned) | **89%** |
| 25% cache: hit rate | 99.8% | **98.3%** |

5c's headline, "5% of the table in RAM removes ~98% of SSD reads and gives ~5,000 tok/s at batch 32", came from the narrow 52 M-token model and **does not hold** for a fully trained one. A fully trained table needs about **25% in RAM** to remove ~98% of SSD reads. 10% removes ~89%. 5c's synthetic Zipf trace was the closer guide: it gave 76% at 10% (measured now: 88-89%) and 90% at 25% (now 98%). It was pessimistic, not optimistic, as 5c noted it would be. 5a's *estimate*, "a 10% cache cuts ~90% of reads", turns out about right (88-89%).

## Results: the faster cache path

- **At 100% hits the new code reaches the 5a RAM path.** At batch 1 it gives 980 tok/s, against 934 for the numpy path in this session and 967 in 5a. The old code gives 337. The fetch itself costs 0.05 ms per step (both layers), against 1.41 ms for the old code and 0.08 ms for numpy. At batch 32 the new code gives 11,829 tok/s, ahead of numpy (9,876) and the old code (10,165).
- **The faster hit path matters most at batch 1, where the old code's per-call overhead dominated.** With a 25% cache, batch 1 went from 276 to 793 tok/s (×2.9). With 10% it went from 199 to 644. With no cache it went from 141 to 225. The new code's miss path is the same `O_DIRECT` page reads, but its thread team only starts when needed and uses finer scheduling. 5c's "the RAM path itself is slow" was a code problem, not a tiering problem.
- **At batch 32 the misses dominate**, so the gain is small at 1-10% (the old and new code are within ~15%). The exception is 25%, where the new code doubled the speed: 4,104 → 8,578 tok/s, which is 0.73× of the whole table in RAM.
- **Remaining gap to the GPU-resident table:** with a 25% RAM cache and the new code, batch 1 is at 0.69× of the GPU table (793 vs 1,151) and batch 32 at 0.44× (8,578 vs 19,428). The rest of the gap is the host round trip per memory layer per step (ids to the CPU, rows back to the GPU), which no cache code removes.

## Packing on a broadly used table (no cache, old code)

| layout | SSD kB/token, b1 | b32 | b32 tok/s |
|---|---|---|---|
| original | 1,033 | 947 | 716 |
| by frequency | 1,026 | 853 | 784 |
| by co-access | **812** | **721** | **906** |

Co-access packing cut pages per token by 21% (batch 1) and 24% (batch 32). It made uncached batch-32 decode 27% faster. In 5c, on the narrow model, the gains were 38% / 42% / 45%. As 5c expected, the gain is smaller on a broadly used table, but it is still positive. With a cache in front, co-access pages gave no clear advantage over frequency pages.

## Verdict (5d)

- **A RAM tier in front of the SSD table: still positive, but it needs ~4-5× more RAM than 5c claimed.** On a fully trained model: 10% of the table in RAM (188 MB) removes ~89% of SSD reads, and 25% (470 MB) removes ~98%. With the new code, a 25% cache gives 793 tok/s at batch 1 and 8,578 tok/s at batch 32, against 225 and 784 with no cache: ×3.5 and ×11. That is 0.8× / 0.73× of the whole table in RAM through the same code. Every run was token-exact.
- **5c's 5% / ~98% / ~5,000 tok/s result was an artefact of an under-trained model.** The front-page line has been corrected.
- **The faster cache path works.** At 100% hits it matches 5a's RAM path (980 vs 967 tok/s at batch 1). At batch 1 it is 2.6-3.2× faster than 5c's code with any cache, and 1.6× faster with no cache. The remaining distance to a GPU-resident table is the host round trip, not the cache.
- **Pin by frequency, and pack by frequency if caching whole pages.** Pinned matched LRU and needs no bookkeeping. A page cache on the original layout wastes most of its space.
- **Not done:** more seeds, LRU in the new code, io_uring/prefetch for the miss path, GPU-side caching of the hot rows (which would remove the round trip for hits), and larger row sizes. *(Part 5e below tries GPU-side hot rows and prefetch.)*

## Files (5d)

| file | what |
|---|---|
| `cache_bench_5d.py` | 5c's benchmark plus the new pinned cache path (`FastMem`) and 5a's numpy RAM path, at batch 1 and 32; exactness checks |
| `fastcache.c` | the faster pinned cache: C de-duplication and inverse index, flat slot array, `O_DIRECT` miss path |
| `test_fastcache.py` | correctness check of `fastcache.c` against numpy on a random table |
| `results/cache_results_5d.json` | all 98 runs, profile skew, val-loss check |
| `results/M1M_130M_5d_summary.json`, `results/M1M_130M_5d_log.jsonl` | the 130 M-token retrain |

Build: `gcc -O2 -fopenmp -shared -fPIC -o libfastcache.so fastcache.c` (and `libcache.so` from `cache.c`, as in 5c).

---

# Part 5e, pilot, draft: hot rows in GPU-accessible memory, misses from the SSD into a unified buffer, and prefetch

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, one seed, 2 timed repeats per configuration. Everything is measured unless marked *estimate*. 5d ended with "the rest of the gap is the host round trip per memory layer per step". This part removes that round trip for hits and measures what is left.

## Model

M1M was re-trained again with the 5a recipe (same code, config and seed, 130 M tokens, alone on the GPU, 50.6 k tok/s, 43 min): **val loss 1.6123** (5a 1.6111, 5d 1.6150). Table use on the 65 k-token train-split profile: layer 2 touched 34% of its rows, layer 5 28%; the top 10% / 25% of rows took 87 / 98.6% (layer 2) and 92 / 99.7% (layer 5) of lookups, the same as 5d. Results: `results/M1M_130M_5e_summary.json`, `_log.jsonl`.

## What the new path does (`unicache.cu`, `unimem.py`)

GB10 has one LPDDR5X pool for CPU and GPU, and GPU kernels can read pinned host memory in place. The 5d path copied the selected row ids to the host on every memory layer, looked them up on the CPU and copied the rows back. The new path keeps the decision on the GPU:

1. **Hit/miss test on the GPU.** A flat row → slot map lives in GPU memory. One small kernel checks all selected rows (batch 1: 128 per layer, batch 32: 4,096). Missing rows are de-duplicated and written to a request list in pinned host memory, and a sequence number is published with a system-scope fence. **If every row hits, nothing goes to the CPU** and the GPU never waits.
2. **CPU service thread.** A thread polls the request words. For a request it reads the missing 4 KiB pages with `O_DIRECT` `pread` (16-thread OpenMP team; page cache never used, and dropped before every run) and copies the rows into a pinned **staging buffer**, then publishes "done".
3. **The GPU waits only if there were misses** (one thread spins on "done"), then a gather kernel reads each row from the hot table or straight from the staging buffer (zero copy) and the usual `embedding_bag` runs on the gathered rows.
4. **Hot table location:** `gpu` = `cudaMalloc`; `zc` = pinned host memory read in place by the GPU (zero copy). Same physical DRAM on GB10.
5. **Prefetch (`pf`).** Before block 1 runs, its input hidden state is pushed through **layer 2's** index (query projection + sub-keys); before block 3, through **layer 5's** index. The predicted rows that are not hot go to a second CPU thread, which reads their pages into a 64 MiB direct-mapped page store per layer. The demand thread checks this store before going to the SSD.

`test_unicache.py` checks the path bit for bit against the GPU table on a random file (hot table in GPU / pinned memory, 0 / 10 / 100% hot, with and without prefetch, 1 to 65,536 rows per call). The CPU side uses `pread`, not io_uring (liburing headers were not installed; *not tried*).

## How predictable are the next layer's rows? (teacher-forced, 16 x 256 validation tokens)

Share of the rows a memory layer actually selects that are found by running its index on an **earlier** hidden state ("cold" = rows outside the 10% / 25% hot set, the only ones worth prefetching):

| predict layer ... from | all rows | cold rows (10% hot) | cold rows (25% hot) |
|---|---|---|---|
| layer 2 from the input of block 1 (one block early; used for prefetch) | 42% | 28% | 21% |
| layer 2 from the input of block 2 (only its own attention early) | 67% | 52% | 45% |
| layer 5 from the input of block 3 (two blocks early; used for prefetch) | 40% | 17% | 12% |
| layer 5 from the input of block 4 | 54% | 29% | 22% |
| either layer from the previous token's rows | 3-4% | ~1% | ~1% |

The residual stream does predict a later layer's rows, but weakly for the rows that matter: one block ahead finds about a quarter of the cold rows, two blocks ahead about an eighth. Rows reused by the next token are rare (~1% of cold rows).

## Results (pinned hot set, original layout, page cache dropped, every SSD read `O_DIRECT`)

tok/s, two timed repeats (shown as one number when within ~3%). "5d C path" is 5d's `fastcache.c` re-run in this session on the same files and hot sets. SSD kB/token counts pages read, including prefetch reads.

| hot rows (both layers) | batch 1: 5d C path | **batch 1: new** | batch 1: new + prefetch | batch 32: 5d C path | **batch 32: new** | batch 32: new + prefetch | SSD kB/token, new (b1 / b32) | ... with prefetch |
|---|---|---|---|---|---|---|---|---|
| none | 184 | **326** | 375 | 789 | **762** | 905 | 1,032 / 945 | 1,093 / 1,076 |
| 1% (19 MB) | 299-337 | **415** | 510 | 1,212 | **1,215** | 1,289-1,359 | 578 / 576 | 684 / 749 |
| 5% (94 MB) | 561 | **722** | 650 | 2,174-2,314 | **2,605** | 2,672-2,770 | 224 / 234 | 306 / 334 |
| 10% (188 MB) | 653 | **849** | 691 | 3,044-3,190 | **4,721-4,781** | 4,633-4,755 | 101 / 107 | 155 / 162 |
| 25% (470 MB) | 816 | **1,032** | 825 | 8,765-9,033 | **10,103-10,575** | 10,374-11,465 | 15 / 16 | 30 / 29 |
| 25%, hot table in pinned host memory (zero copy) | | **1,024** | 822 | | **10,504-10,683** | 11,155-11,434 | 15 / 16 | 30 / 29 |
| 100% (1.88 GB), 5d C path in RAM | 963-988 | | | 9,996-10,195 | | | 0 | |
| 100%, new path, hot table in GPU memory / zero copy | | **1,111-1,131 / 1,099-1,120** | | | **24,490-25,161 / 25,061-25,136** | | 0 | |
| **table in GPU memory, plain `embedding_bag` (5a-5d reference)** | **1,127-1,161** | | | **19,434-19,943** | | | 0 | |

**Exactness.** All 88 timed runs produced exactly the same tokens as the GPU-resident table, and the teacher-forced validation loss on 64 x 256 tokens was bit-identical for the GPU table and the new path with 10% hot rows and prefetch on (1.547834 both). No GPU wait timed out and no read failed.

## Reading the results

- **The host round trip for hits is gone.** With every row hot, the new path runs at the GPU-table speed at batch 1 (1,111-1,131 vs 1,127-1,161 tok/s) and the hot table can sit in pinned host memory with no loss (zero copy, 1,099-1,120). The 5d C path needed 1.04 ms per step for the same thing; the new path needs 0.88.
- **At batch 32 the new path at 100% hot is faster than our "all in GPU" reference** (~24.8 k vs ~19.6 k tok/s). The reference runs `embedding_bag` directly on the 1 M-row table; the new path first gathers the selected rows into a small contiguous buffer and runs the same `embedding_bag` on that. We did not profile why the direct call is slower at batch 32; it means the 19,428 tok/s of 5d was not the ceiling for a GPU-resident table. Against the faster ceiling, the gaps below are larger than against the old one.
- **Batch 1, 25% hot: 1,032 tok/s**, 0.89x the GPU-table reference and 0.92x the new path at 100%, up from 793 (5d) / 816 (5d C path, this session). 10% hot gives 849 (5d C path 653). The ~1.5% of rows that still miss cost one SSD round trip per layer on most steps (0.14 ms of CPU service per step).
- **Batch 32 is still SSD-bound below 25%.** With 25% hot, 4 rows per token miss (~128 per layer per step), and the GPU waits ~1.7-1.9 ms per step for them: 10.1-10.7 k tok/s, about **0.53x the plain GPU-table reference and 0.42x the new path at 100%**. 10% hot gives 4.7 k (5d C path 3.1 k). At 0-5% hot the new path is no faster than 5d's: the step time is the SSD.
- **Prefetch: mixed, mostly negative when the cache is large.** It helps when many rows miss (no cache: +15% at batch 1 and +19% at batch 32; 1%: +23% / +6-12%) and slightly at batch 32 with 25% hot (+3-8%). It **hurts batch 1 at 5-25% hot by 10-20%**: only ~12-28% of the cold rows are predicted, so most prefetch reads are wasted (SSD kB/token roughly doubles at 25%), and those reads compete with the demand reads that the GPU is actually waiting for. 17-42% of demand pages were found in the prefetch store.
- **What would close the rest of the gap** (*estimates, not measured*): more hot rows (the 100% runs show the path itself costs nothing), page packing by co-access (5c/5d: -21-24% pages), a better early predictor (only ~25% of cold rows one block ahead), or letting the GPU continue other streams while one stream waits for its misses.

## Verdict (5e)

- **GPU-side hit test + unified staging works and is exact.** It removes the per-layer host round trip for hits: at 100% hot it matches the GPU table at batch 1, and a hot table in pinned host memory (zero copy) is as fast as one in GPU memory on GB10.
- **With 25% of the table hot (470 MB): 1,032 tok/s at batch 1 (0.89x of the GPU table, was 0.69x in 5d) and 10.1-10.6 k at batch 32 (0.53x of the old GPU reference, was 0.44x).** Batch 1 is nearly closed; batch 32 is not, because the remaining misses still cost an SSD round trip every step.
- **Our old all-in-GPU batch-32 reference (19,428) was beatable:** gathering the selected rows first runs at ~24.8 k tok/s. Against that faster reference the batch-32 gap at 25% hot is ~2.4x; against the old one it is ~1.9x.
- **Prefetching from an earlier layer's hidden state is weak here:** ~1/4 (one block ahead) to ~1/8 (two blocks ahead) of the cold rows. It helps only when the cache is small or absent and costs 10-20% at batch 1 when the cache is large. Not recommended in this form.
- **Not done:** more seeds, io_uring, co-access packing with the new path, overlapping one stream's misses with other streams' compute, a learned predictor for prefetch, and larger rows.

## Files (5e)

| file | what |
|---|---|
| `unicache.cu` | GPU hit/miss test, wait and gather kernels; CPU demand and prefetch service threads (`O_DIRECT` `pread` into pinned staging / page store) |
| `unimem.py` | Python wrapper (buffers, hot set in GPU or pinned memory, `fetch` / `prefetch`) |
| `test_unicache.py` | bit-exact check against a GPU table on a random file |
| `cache_bench_5e.py` | retrained-model sweep: GPU table, 5d C path, new path with / without prefetch, batch 1 and 32; prefetch-recall measurement; val-loss check |
| `results/cache_results_5e.json` | all 88 runs, recall table, skew, val-loss check |
| `results/M1M_130M_5e_summary.json`, `results/M1M_130M_5e_log.jsonl` | the 130 M-token retrain |

Build: `nvcc -O2 -arch=sm_121 -shared -Xcompiler -fPIC,-fopenmp -o libunicache.so unicache.cu -lgomp` (and `libfastcache.so` as in 5d).

---

# Part 5f, pilot, draft: asynchronous SSD miss reads (io_uring), read-ahead and two streams

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, one seed, 2 timed repeats per configuration (3 for the GPU-table reference). Everything is measured unless marked *estimate*. 5e closed most of the batch-1 gap but left batch 32 at 0.53x of the GPU table, because the remaining misses cost an SSD round trip on every step. This part changes only the CPU side of the miss path. The ideas come from the MIT-licensed `strata-relic` project ("submit all missing rows as overlapped direct reads before waiting", read-ahead driven by an earlier prediction). Its code was not used.

## Model

M1M was re-trained a third time with the 5a recipe (same code, config and seed, 130 M tokens, alone on the GPU, 51.1 k tok/s, 42 min): **val loss 1.6101** (5a 1.6111, 5d 1.6150, 5e 1.6123). Table use on the 65 k-token train-split profile: layer 2 touched 35% of its rows and layer 5 29%. The top 10% / 25% of rows took 86 / 98.4% (layer 2) and 91 / 99.5% (layer 5) of lookups, the same as 5d and 5e. Results: `results/M1M_130M_5f_summary.json`, `_log.jsonl`.

## What changed (`unicache5f.cu`)

The GPU side is 5e's, unchanged: the hit test runs on the GPU, misses go to a request list in pinned memory, the GPU waits only when something missed, and gathering is zero copy from the staging buffer. Only the CPU service changes:

- **5e:** one thread per request type. A demand request is served by a 16-thread OpenMP team doing blocking `O_DIRECT` `pread`s, so at most 16 reads are in flight.
- **5f:** one service thread owns one `io_uring` (liburing 2.5, registered `O_DIRECT` files). For a request it de-duplicates the missing 4 KiB pages and **submits every read at once** (one SQE per page, up to 4,096 in flight), then collects completions. It never blocks on one request. While one layer's or one stream's reads are in flight, it keeps accepting new requests and completions, so requests from several layers or CUDA streams overlap.
- **Read-ahead** goes through the same ring into 5e's 64 MiB direct-mapped page store per layer. At most 512 read-ahead reads are in flight, and requests beyond that are dropped. Unlike 5e, a demand page that is still being read ahead is not read a second time: the demand request waits for that read. Two predictors were tried, both using the next memory layer's index on an earlier hidden state: **far** = 5e's (layer 2 from block 1's input, layer 5 from block 3's) and **near** = one sub-layer early (layer 2 from block 2's input, layer 5 from block 4's). In 5e's teacher-forced measurement these find ~21-28% and ~45-52% of the cold rows respectively.
- **Two streams (`2s`, batch 32 only):** the batch is split into two micro-batches of 16 on two CUDA streams, so one micro-batch's GPU work can run while the other waits for its misses.

`test_unicache5f.py` checks the path bit for bit against a GPU table on a random file. It covers the hot table in GPU or pinned memory, 0 / 10 / 100% hot, read-ahead off and on with no delay before the demand fetch (so read-ahead races the demand reads), read-ahead caps of 512 and 8, two layer instances served at once from two CUDA streams, and 1 to 65,536 rows per call. All passed with no read errors or GPU wait timeouts.

Indicative raw read latency (`iobench.c`, random 4 KiB `O_DIRECT` reads, measured while the retrain was using the GPU, so noisy): 128 pages took 0.36 ms with one io_uring batch (0.31 ms with SQPOLL), against 2.4 ms mean / 1.2 ms median for a 16-thread pread team and 0.79 ms for 64 threads.

## Results (pinned hot set, original layout, page cache dropped before every run, every SSD read `O_DIRECT`)

tok/s, mean of two timed repeats; ranges are given where the repeats differ by more than ~3%. **This session ran on a different Spark from 5e, and that Spark's GPU-table reference is faster** (batch 32: 27.5 k vs 19.4-19.9 k in 5e; batch 1: 1,098 vs 1,127-1,161). The cause was not isolated, and the GPU clock settings of the two runs may differ. So the **"5e path (this session)"** column is the like-for-like comparison: 5e's `unicache.cu` re-run here on the same files and hot sets. "5e (published)" is copied from the 5e table above.

| hot rows (both layers) | b1: 5e (published) | b1: 5e path (this session) | **b1: 5f io_uring** | b1: 5f + read-ahead far / near | b32: 5e (published) | b32: 5e path (this session) | **b32: 5f io_uring** | b32: 5f + read-ahead far / near | b32: 5f, 2 streams | SSD kB/token (b1 / b32) |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 326 | 322 | **689** | 643 / 663 | 762 | 781 | **2,415** | 2,500 / 2,360-2,519 | 2,275 | 1,031 / 920 |
| 1% (19 MB) | 415 | 420 | **785** | 691 / 707 | 1,215 | 1,202 | **3,662** | 3,541 / 3,590 | 3,648 | 590 / 569 |
| 5% (94 MB) | 722 | 705 | **915** | 764 / 779 | 2,605 | 2,561 | **7,195** | 6,010 / 6,132 | 7,256 | 237 / 235 |
| 10% (188 MB) | 849 | 852 | **1,003** | 814 / 821 | 4,721-4,781 | 4,601 | **11,283** | 9,176 / 9,707 | 12,045 | 107 / 107 |
| 25% (470 MB) | 1,032 | 1,017 | **1,033** | 819 / 819 | 10,103-10,575 | 10,492-11,183 | **18,783-19,334** | 15,459 / 16,124 | 15,489 | 16 / 17 |
| 100% (1.88 GB) | 1,111-1,131 | 1,025 | 1,029 | | 24,490-25,161 | 25,941 | 25,699 | | 15,401 | 0 |
| table in GPU memory (`embedding_bag`) | 1,127-1,161 | **1,098** | | | 19,434-19,943 | **27,475** | | | 16,091 (2 streams) | 0 |

Read-ahead adds SSD traffic. At batch 1, counted kB/token was +0 to +100 (far) and −124 to +33 (near). 17-65% of demand pages came from the read-ahead store or from a read-ahead already in flight. Full numbers, including counted pages, service time per step and missing rows per token, are in `results/cache_results_5f.json` (119 runs).

**Exactness.** All 119 timed runs produced exactly the same tokens as the GPU-resident table run with the same batch split. The two-stream runs match the two-stream GPU table, but not the unsplit one: a 16-row micro-batch changes BF16 reduction shapes in the dense layers, which is not a property of the SSD path. Teacher-forced validation loss on 64 x 256 tokens was bit-identical for the GPU table and 5f with 10% hot (1.545462 both). No read failed and no GPU wait timed out.

## Reading the results

- **Submitting all misses at once is the big win.** With the same hot set, the same pages and the same GPU side, the io_uring path is 1.8-3.1x faster than 5e's pread team at batch 32 and 1.0-2.1x faster at batch 1. The CPU service time per step (request seen -> done) at batch 32 falls from 39.8 to 12.0 ms with no cache, from 5.7 to 1.6 ms at 10% hot, and from 1.7 to 0.44 ms at 25% hot. SSD traffic is unchanged (same pages). Only the queue depth changed, from 16 to "everything missing".
- **The batch-32 gap at 25% hot: 0.39x -> 0.69x of the GPU table** (this session: 19.1 k vs 27.5 k tok/s; the 5e path gives 10.8 k). Against 5f's own 100%-hot ceiling (25.7 k) it is 0.74x. The step takes 1.68 ms against 1.17 ms for the GPU table. ~4 rows per token still miss (~130 pages per layer per step), and serving them costs ~0.22 ms per layer, which is about one NVMe random-read latency. **10% hot at batch 32 now gives 11.3 k, more than 25% hot gave with the 5e path.**
- **Batch 1 at 25% hot was already near the ceiling** and stays there (1,033 vs 1,029 at 100% hot, 0.94x of the GPU table). The gains at batch 1 are at small caches: no cache goes from 322 to 689 tok/s (x2.1) and 5% from 705 to 915.
- **Read-ahead does not help, even through the ring.** It hurts at every cache size at batch 1 (−4 to −21%) and at 5-25% hot at batch 32 (−14 to −19%). At 0-1% hot at batch 32 it is within −3 to +4%, which is noise. The near predictor is better than the far one (more demand pages found, fewer wasted reads), but once demand reads are cheap, the extra GPU work (an extra index lookup per memory layer) and the extra SSD reads cost more than they save. At batch 32 with a small cache the 512-in-flight cap was hit constantly (`pf_dropped`), so most predictions were never even issued.
- **Two streams do not help in this harness.** Splitting the batch already costs 41% on the GPU-table reference (16.1 k vs 27.5 k), because this is eager PyTorch and every kernel launch is now doubled at batch 16. The SSD overlap it buys is visible (at 10% hot it beats one stream, 12.0 k vs 11.3 k) but it loses at 0% and 25%. With CUDA graphs or a fused decoder the split might pay off (*not tested*).
- **What is left** (*estimates*): at 25% hot the remaining cost is one SSD latency per memory layer per step (~0.2 ms each). Only fewer misses (more hot rows, or co-access packing, which cut pages 21-24% in 5c/5d) or hiding that latency behind other GPU work would remove it. The 5e read-ahead predictors are too inaccurate to hide it, and the two-stream split is too expensive in eager PyTorch.

## Verdict (5f)

- **Asynchronous, all-at-once miss reads (borrowed from strata-relic): clearly positive, and exact.** Same pages, same hot set: batch 32 is 1.8-3.1x faster (3.1x with no cache, 1.8x at 25% hot) than 5e's path at every cache size, and batch 1 is up to 2.1x faster at small caches. At 25% hot, batch 32 goes from 0.39x to **0.69x** of the GPU-resident table (like-for-like, this session). Against 5e's published 0.53x the ratio also improves, but the references were measured on different Sparks.
- **25% hot at batch 1 stays at ~0.94x of the GPU table**. It was already close to the ceiling in 5e.
- **Read-ahead from an earlier hidden state: still not worth it.** It is negative with any cache, even when issued through the same ring and with in-flight reads reused. The near predictor (one sub-layer early) is better than 5e's but still loses.
- **Two CUDA streams: negative here.** Launch overhead of the micro-batch split outweighs the overlap in eager PyTorch.
- **Not done:** more seeds, co-access packing with the new path, CUDA graphs for the split, larger rows, and SQPOLL in the full sweep (only in the microbenchmark).

## Files (5f)

| file | what |
|---|---|
| `unicache5f.cu` | 5e's GPU kernels plus an `io_uring` service thread: all missing pages of a request submitted at once, requests overlapped, read-ahead through the same ring with in-flight reuse |
| `unimem5f.py` | thin wrapper over `unimem.py` (5e) for the 5f library's extra counters and config |
| `test_unicache5f.py` | bit-exact check against a GPU table (read-ahead racing demand, two streams, caps 512/8) |
| `cache_bench_5f.py` | the sweep: GPU table, 5e path, 5f path, read-ahead far/near, two streams, batch 1 and 32; val-loss check |
| `iobench.c` | raw random-read latency: pread team vs one io_uring batch |
| `results/cache_results_5f.json` | all 119 runs, profile skew, val-loss check |
| `results/M1M_130M_5f_summary.json`, `results/M1M_130M_5f_log.jsonl` | the 130 M-token retrain |

Build: `nvcc -O2 -arch=sm_121 -shared -Xcompiler -fPIC -o libunicache5f.so unicache5f.cu -luring` (needs `liburing-dev`); `gcc -O2 -fopenmp -o iobench iobench.c -luring`.
