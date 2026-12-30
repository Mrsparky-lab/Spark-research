# Part 11c, pilot, draft: Qwen4-35B-A3B at ~2 bits with its n-gram table on SSD

**Status: pilot / draft.** One morning (30 Dec 2026). Evaluation on one GB10 Spark plus an M5 Max laptop. One calibration set, one run per variant. Everything here is measured unless marked *quoted*. HumanEval differences of 3-5 problems out of 164 are within the noise we see between near-identical builds.

## Question

1. Does Part 11's recipe (GPTQ into llama.cpp `Q2_0` for the routed experts) carry over to Qwen4-35B-A3B?
2. If the model's 20.5B-value n-gram ("engram") lookup table stays on SSD and is read lazily, does the model run in about 12-14 GB of RAM?
3. Can the table itself be squeezed from its shipped 16 bits down to 8, 5, 4, 3 and 2 bits?

## Model facts (checked 30 Dec 2026)

- Licence: Apache-2.0 (Qwen/Qwen4-35B-A3B).
- 35.9B transformer parameters: 33.0B in routed experts (40 layers × 256 experts, top-8, plus 1 shared expert) and 2.9B in everything else. Hidden size 2048. A 3:1 linear-attention : full-attention pattern. 1 MTP layer, which llama.cpp loads but does not use here.
- **Plus the n-gram table**, `per_layer_token_embd`: 160,003,584 rows × 128 = 20.5B values, used by one layer. It ships in BF16 (41.0 GB).
- In llama.cpp the table is a separate GGUF shard. With `-lm mmap -lzm on`, its rows are read from SSD on demand and never uploaded to the GPU.

## What ran

- **Engine:** the same llama.cpp build as Part 11 (CUDA 13, sm_121; a Metal build of the same source on the Mac). Flags: `-ngl 99 -lm mmap -lzm on -fa on`, plus `--cache-ram 0` on the server (see the memory notes).
- **Reference:** unsloth `UD-Q4_K_XL`, with experts at Q4_K/Q5_K/Q6_K and an IQ4_NL table.
- **Public 2-bit comparison:** unsloth `UD-IQ2_XXS`. Its experts are a mix of IQ2_XXS, IQ2_XS, IQ2_S, IQ3 and Q4_K, averaging **2.47 bpw**. The rest of the model averages 6.07 bpw. Its table is the same IQ4_NL table as the reference's.
- **Ours, "GPTQ Q2_0":**
  1. `llama-quantize` from the BF16 GGUF makes a container: everything except the experts and the table at Q6_K. Router weights and norms stay F32.
  2. The routed experts of layers 0-39 are then overwritten in place with our GPTQ codes (`assemble.py`). Result: experts **2.25 bpw (9.29 GB)**, rest 6.82 bpw (2.45 GB), **core 11.75 GB**.
  3. The GPTQ recipe is Part 11 v1 unchanged: damping 0.3 × mean diag(H), 128-column blocks, a 48-way scale search per group of 64, the down projection calibrated on quantised gate/up outputs, and every 8th token held out for error statistics.
  4. Calibration is the same 256 × 512 tokens as Part 11: half WikiText-103 train, half Python standard-library source. Activations were captured on the 4-bit reference with Part 11's `llama-imatrix` patch (`../qwen38-2bit/imatrix_dump_patch.py`).
  5. GPTQ took 37 s per layer on one GB10, 25 min in total.
- **Plain rounding control (RTN):** the same container with importance-weighted plain rounding in place of GPTQ.
- **Table variants:** all share the identical GPTQ core and differ only in the third shard.

| table | type | size | relative RMSE vs BF16 | source |
|---|---|---|---|---|
| shipped | BF16 | 40.96 GB | 0 | converted checkpoint |
| 8-bit | Q8_0 | 21.76 GB | 0.005 *(quoted, unsloth card)* | unsloth `engram/` |
| 5-bit | Q5_1 | 15.36 GB | 0.038 *(quoted)* | unsloth `engram/` |
| 4-bit | IQ4_NL | 11.52 GB | 0.076 *(quoted)* | unsloth (the reference's own table) |
| 4-bit | Q4_0 | 11.52 GB | 0.086 | ours, `table_q.py` |
| 3-bit **emulated** | stored as Q4_0 | 11.52 GB (a real 3-bit type would be ~7.4 GB) | 0.174 | ours, `table_q.py` |
| 2-bit | Q2_0 | 5.76 GB | n/a | `llama-quantize` |

- **Why the 3-bit table is emulated:** the table rows are 128 wide. llama.cpp's ~3-bit types (Q3_K, IQ3_*) need rows that are a multiple of 256, so there is no 3-bit type that fits. The nearest real types are IQ4_NL/Q4_0 (4.5 bpw) and Q2_0 (2.25 bpw). The 3-bit row therefore uses only 8 of Q4_0's 16 levels in each block of 32. It shows 3-bit **quality** at 4-bit **size**.
- **Evaluation (Spark):** all on one GB10, on the same files as Part 11.
  - WikiText-2 test perplexity: 40 × 2048 tokens.
  - KL against the reference: WikiText-2, 24 × 1024 tokens.
  - Code KL: 40 × 1024 tokens of held-out Python.
  - HumanEval: all 164 problems, greedy, thinking off, sandboxed tests (Part 11's harness).
  - `llama-bench`: pp512 / tg128, three repeats.
  - Memory and SSD: drop the page cache, start `llama-server`, then sample `/proc/PID/status`, `/proc/PID/io` and the GPU memory of the process (`nvidia-smi --query-compute-apps`) every 0.5 s. SSD bytes per token are the server's `read_bytes` over a cold 256-token code generation, with the cache dropped just before it (`ssd_probe.py`).
- **Evaluation (Mac):** the same HumanEval prompts and code extraction, tests under `sandbox-exec` (`humaneval_mac.py`). `llama-bench` pp512 / tg128, and `ps` RSS sampled every 1 s. The page cache was **not** dropped on the Mac, because there is no passwordless `purge`.

## Results: Spark (one GB10)

| build | experts bpw | table | files on disk (core + table) | RAM: GPU + host, steady after HumanEval | WikiText-2 ppl | KL wiki / code | same top token | HumanEval | decode tok/s | prompt tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| ref UD-Q4_K_XL | ~4.9 | IQ4_NL | 25.1 + 11.5 | 24.5 GiB (22.9 GPU) | **6.196** | 0 / 0 | 100% | **154/164 (93.9%)** | 56.7 | 2,364 |
| unsloth UD-IQ2_XXS | 2.47 | IQ4_NL | 12.4 + 11.5 | 13.6 GiB (11.4 GPU) | 6.541 | **0.263 / 0.155** | **80.6%** | **152/164 (92.7%)** | 70.8 | 2,327 |
| **ours GPTQ Q2_0** | 2.25 | BF16 (shipped) | 11.75 + 41.0 | ~13.1 GiB (10.9 GPU) | 7.105 | 0.413 / 0.255 | 75.5% | 145/164 (88.4%) | 70.3 | 2,367 |
| ours GPTQ Q2_0 | 2.25 | Q8_0 | 11.75 + 21.8 | 13.2 GiB | 7.101 | 0.413 / 0.255 | 75.2% | 141/164 | 70.6 | 2,389 |
| ours GPTQ Q2_0 | 2.25 | Q5_1 | 11.75 + 15.4 | 13.1 GiB | 7.109 | 0.415 / 0.254 | 75.4% | 141/164 | 70.4 | 2,393 |
| ours GPTQ Q2_0 | 2.25 | IQ4_NL | 11.75 + 11.5 | 13.1 GiB | 7.109 | 0.414 / 0.253 | 75.4% | 140/164 | 70.5 | 2,411 |
| ours GPTQ Q2_0 | 2.25 | Q4_0 | 11.75 + 11.5 | 13.1 GiB | 7.111 | 0.414 / 0.260 | 75.1% | 135/164 | 70.4 | 2,413 |
| ours GPTQ Q2_0 | 2.25 | 3-bit (emulated) | 11.75 + 11.5 (7.4 if real) | 13.1 GiB | 7.119 | 0.414 / 0.267 | 75.6% | 137/164 | 70.6 | 2,397 |
| ours GPTQ Q2_0 | 2.25 | Q2_0 | 11.75 + 5.8 | ~13.1 GiB | **7.396** | **0.476 / 0.427** | 73.9% | 140/164 | 70.6 | 2,477 |
| ours RTN Q2_0 (control) | 2.25 | IQ4_NL | 11.75 + 11.5 | n/a | 7.555 | 0.499 / 0.276 | 73.8% | not run | 70.5 | 2,409 |

Standard errors: perplexity ±0.08-0.10, wiki KL ±0.005-0.008, same-top ±0.4 points. The reference's first bench (45.0 tok/s) overlapped CPU-heavy work and was replaced by a clean re-run (56.7). Raw files are in `results/`.

### Memory: does the model run in ~12-14 GB?

**Yes, on the Spark.** With the table on SSD:

- The process holds about **10.9 GiB of GPU memory**: 10.3 GiB of weights, 0.2 GiB of KV and recurrent state at 8K context, and 0.1 GiB of compute buffers.
- On the host it holds about **0.8 GiB** of anonymous memory and **1.3-1.4 GiB** of table pages in the page cache after all 164 HumanEval problems.
- Total: **about 13.1 GiB**. It is 12.4 GiB right after the short probe.
- The drop in MemAvailable agrees: 12.1-12.3 GiB.
- The page-cache part is **the same for every table precision** (1.30-1.40 GiB from Q2_0 to BF16), for the reason given in the SSD section below.

Two caveats:

- **Loading peaks at ~21.8 GiB of RSS + GPU.** llama.cpp maps the core file and copies it to the GPU, so for a few seconds the core is counted twice: once as page cache, once as GPU memory. Page cache can be reclaimed, so this should not stop a 16 GB machine from loading it, but we did not test on one. On the Mac, Metal uses the mapped file directly, so nothing is copied.
- **`llama-server`'s default 8 GiB host prompt cache** (`--cache-ram`) grew to ~9 GiB of anonymous memory during HumanEval in our first runs. All final numbers use `--cache-ram 0`. Anyone targeting 16 GB should set it.

### SSD traffic and the table size

| table | cold code generation: SSD bytes per token | cold chat | warm (same prompt again) | decode tok/s cold / warm |
|---|---|---|---|---|
| BF16 | 543 KB | 59 KB | 0 | 67.1 / 68.4 |
| Q8_0 | 539 KB | 58 KB | 0 | 67.3 / 68.4 |
| IQ4_NL | 540 KB | 57 KB | 0 | 67.3 / 69.1 |
| Q2_0 | 541 KB | 56 KB | 0 | 67.5 / 68.1 |
| ref UD-Q4_K_XL (IQ4_NL) | 547 KB | 57 KB | 0 | 54.9 / 55.2 |

- **Bytes read per token do not depend on table precision.** A row is 256 bytes in BF16 and 36 bytes in Q2_0. But reads happen in pages with the kernel's mmap read-around, so each missed row costs the same few tens of KB whatever its size. (The first cold request reads more, ~540 KB per token, because it also faults in cold pages; the chat request right after it reads ~57 KB per token.)
- **Decode speed is not limited by the SSD at this rate.** Cold and warm runs differ by 1-3%, and every table precision decodes at the same 70 tok/s in `llama-bench`.
- What a smaller table buys is **disk space, and the chance to keep the whole table in RAM**: 41 GB in BF16, 11.5 GB at 4-bit, 5.8 GB at 2-bit. Nothing here needed the whole table in RAM, so we did not measure that case.

## Results: Mac (M5 Max, 48 GB, llama.cpp Metal)

Same files, copied over the LAN (sha256 checked). Our build uses the IQ4_NL table.

| build | disk (core + table) | RSS peak (mapped weights + table pages) | process footprint (dirty) | HumanEval | decode tok/s (tg128) | prompt tok/s (pp512) | median decode in HumanEval |
|---|---|---|---|---|---|---|---|
| ours GPTQ Q2_0 + IQ4_NL | 11.75 + 11.5 GB | 14.0 GiB | 0.56 GiB (peak 0.70) | 138/164 (84.1%) | 55.1 | 1,163 | 53.1 |
| unsloth UD-IQ2_XXS | 12.4 + 11.5 GB | 14.9 GiB | 0.56 GiB (peak 0.70) | **151/164 (92.1%)** | 52.8 | 1,056 | 51.8 |
| *Part 12 MLX 4-bit* | 31.3 GB (table resident) | 33.4-34.9 GB peak | | *148/164 (90.2%)* | *82.2* | *4,071 (at 4K)* | |
| *Part 12 MLX oQ2.5e* | 27.8 GB (table resident) | 28.6-30.0 GB | | *145/164 (88.4%)* | *80.7* | *4,166* | |
| *Part 12 MLX plain 3-bit* | 24.3 GB | 26.5-27.9 GB | | *117/164 (71.3%)* | *88.5* | *3,989* | |

(Italic rows: Part 12 MLX baselines, measured earlier with a different engine.)

- On the Mac, the HumanEval scores match the Spark within noise: ours 138 vs 140, unsloth's 151 vs 152.
- **Memory:** both 2-bit builds run with the table on SSD in **about 14-15 GiB** of resident memory, against 33-35 GB for the MLX 4-bit build. The RSS is almost entirely mapped file pages, which macOS can evict. Only ~0.6 GiB is the process's own dirty memory.
- **Speed:** llama.cpp Metal decodes at 53-55 tok/s, about **33% slower** than MLX on the same laptop (80-88). Prompt processing is 3.5x slower. It is also slower than the GB10 (70 tok/s), even though the laptop reads memory 2.4x faster (Part 12). For this model, llama.cpp's Metal path is the bottleneck, not memory bandwidth. MLX cannot yet keep this table on disk; it loads all shards.

## What this means (honest verdict)

1. **Target met on memory.** Qwen4-35B-A3B at ~2 bits, with its 20.5B-value table read lazily from SSD, runs in **~13 GiB on a GB10** (10.9 GiB GPU + ~2 GiB host) and **~14 GiB RSS on the Mac**. The 4-bit reference needs ~24.5 GiB. The load-time peak and `--cache-ram` caveats above apply.
2. **The table can be squeezed to 4 bits for free, and to 3 bits almost for free. 2 bits hurts code.**
   - From BF16 down to emulated 3-bit, perplexity (7.10-7.12), wiki KL (0.413-0.415) and the same-top rate (75.1-75.6%) do not move beyond their error bars.
   - Code KL rises slightly at 4-bit Q4_0 (0.260) and at 3-bit (0.267), from 0.253-0.255.
   - The 2-bit table is the first clear loss: perplexity 7.40 (+4%), wiki KL 0.476 (+15%), and **code KL 0.427 (+68%)**.
   - HumanEval moves within 135-145 across all table variants with no trend, which is noise at this sample size.
   - **Recommendation:** the IQ4_NL table (11.5 GB), or a real 3-bit table if llama.cpp gains a type that fits 128-wide rows (~7.4 GB).
3. **Our GPTQ Q2_0 is clearly worse than unsloth's UD-IQ2_XXS on this model.** This is a negative result.
   - At about the same core size (11.75 vs 12.4 GB), unsloth has KL 0.263 vs 0.413 and code KL 0.155 vs 0.253. HumanEval is 152 vs 140-145 on the Spark and 151 vs 138 on the Mac. Perplexity is 6.54 vs 7.11.
   - unsloth spends ~10% more bits on the experts (2.47 vs 2.25 bpw), mixed by layer and tensor. It uses E8-lattice IQ2 codebooks, which pack better than `Q2_0`'s 4-level grid, and an importance-weighted allocation.
   - This matches Parts 11 and 11b: at ~2 bits **the format and the bit allocation matter more than the rounding algorithm**.
   - GPTQ still beats plain rounding in the same format: KL 0.413 vs 0.499, mean per-layer expert-output error 0.171 vs 0.277, lower in all 40 layers.
4. **Speed:** every 2-bit build decodes at ~70 tok/s on one GB10, 24% faster than the 4-bit reference (56.7). The table precision does not change speed.
5. **Which file to use for a 16 GB-class machine:** unsloth `UD-IQ2_XXS` with the IQ4_NL table on SSD, not our build. Our Q2_0 core is the base for Part 11e (QAD-style repair of the scales). The obvious next step is our GPTQ applied to IQ2-type formats, or Part 11b's usage-based mixed precision, rather than plain `Q2_0`.

## Expert coverage in calibration

- 131,072 tokens × 8 routes give a median of ~2,300 tokens per expert per layer. That is more than the 2,048 input dimensions, so coverage is better than for Qwen3.8 in Part 11.
- 48 of 10,240 experts got **0** tokens, with at most 8 in any layer. These fell back to plain MSE rounding.
- 160 experts got fewer than 16 tokens, and 322 got fewer than 64.

## Incidents

- At 06:03 our disk guard (minimum 40 GB free) stopped the assembly step. The BF16 source, the activation dumps and the table variants had filled the disk to 39 GB free. We freed space by deleting the activation dumps and the BF16 core shards (GPTQ was finished), then re-ran the assembly. Nothing else was affected.
- The first HumanEval runs of the BF16 and Q2_0 table variants used the default server prompt cache. Their memory was re-measured with `--cache-ram 0` (`results/gptq-t*-mem`). Their quality numbers are unaffected.

## Not done / to do

- No real 3-bit table, because llama.cpp has no type for 128-wide rows.
- No ISTA GSQ-RCO Qwen4 build: the smallest one public is IQ2_S at 13.4 GB.
- No load test on an actual 16 GB machine or a 12 GB GPU.
- No MTP drafting. One calibration set, one seed, and greedy HumanEval with thinking off only.
- Mac numbers were taken without dropping the page cache.

## Files

- `gptq_q2.py`: Part 11's GPTQ/RTN into `Q2_0`, with hidden size, top-k and layer ranges as flags.
- `assemble.py`: in-place replacement of the expert tensors across split files, with byte checks.
- `quant.sh`: builds the container. `dump.sh`: activation capture.
- `table_q.py`: table to Q4_0 or emulated 3-bit, copying the header exactly. `restamp.py`: renumbers a table shard within a split.
- `eval.sh`, `ssd_probe.py`, `memsum.py`, `gpu_wait.sh`, `chain_eval.sh`: Spark evaluation.
- `mac_eval.sh`, `humaneval_mac.py`: Mac evaluation.
- `results/`: per-build summaries (perplexity and KL statistics, bench, HumanEval per task, SSD and memory), per-layer GPTQ statistics, the container's quantisation types, and the logs. No weights are committed.

Third-party: Qwen4-35B-A3B (Apache-2.0); GGUFs by unsloth; llama.cpp (MIT); WikiText (CC BY-SA); HumanEval (MIT).
