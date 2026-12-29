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
| `guard.sh` | safety guard (stops the runs if memory or disk runs low or another large job starts) |
| `results/` | summaries, training logs, serving and index JSON |

Build: `gcc -O2 -fopenmp -shared -fPIC -o libfetch.so fetch.c`. Page cache dropped with `sync; echo 1 > /proc/sys/vm/drop_caches` (root).
