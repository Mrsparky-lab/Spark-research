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

---

# Part 11e, pilot, draft: repairing our 2-bit Qwen4 by retraining only the scales (QAD-lite)

**Status: pilot / draft.** One day (30 Dec 2026), one GB10 Spark for training and evaluation, plus the M5 Max laptop for a re-check. One training run, one seed, no hyper-parameter search. Everything is measured unless marked *quoted*.

## Question

Our GPTQ `Q2_0` build from Part 11c loses clearly to unsloth's `UD-IQ2_XXS`. Can a cheap repair step close that gap while keeping the file format, the size and the 2-bit codes unchanged? The repair keeps every 2-bit code frozen and retrains only the per-block scales against a 4-bit teacher.

## Method actually used

- **Idea:** the second stage of EfficientQAT, "E2E-QP" (Chen et al., arXiv:2407.11062): train only the quantisation step sizes end to end with every integer weight frozen. PEQA (Kim et al., arXiv:2305.14152) also fine-tunes only the scales of a sub-4-bit integer model. Both citations were checked on arXiv.
  - We did **not** run EfficientQAT's first stage, Block-AP, which trains all weights block by block. That would change the codes.
  - We did **not** train LoRA adapters. Nothing was merged.
- **Trained:** one number `s` per `Q2_0` block of 64 weights, in the routed experts of layers 0-39. The scale is `d = d0 · exp(s)`, with `d0` the GPTQ scale and `s` starting at 0. That is **503.3M scalars**, the fp16 `d` field of each 18-byte block.
- **Frozen:**
  - every 2-bit code;
  - every non-expert weight;
  - the router;
  - the n-gram table;
  - the MTP layer (layer 40), which llama.cpp does not use here.
- **Model in PyTorch:** the `qwen4_moe` text model from `transformers` 5.27.1, with these parts swapped in:
  - **Routed experts:** a module holding the packed `Q2_0` codes on the GPU, dequantised on the fly (`p11e_model.py`). The gradient reaches `s` through the scale.
  - **Non-expert weights:** the original BF16 checkpoint (only the shards without experts were downloaded, 84 GB).
  - **n-gram table:** the BF16 table, memory-mapped from SSD and gathered on the CPU.
  - **Kernels:** `flash-linear-attention` 0.6.2 (Triton) for the linear-attention layers.
- **Check against llama.cpp:** WikiText-2 test, 8 × 2048 tokens.

  | build | perplexity in our PyTorch model | perplexity in llama.cpp |
  |---|---|---|
  | student (our 2-bit, BF16 non-expert weights) | 6.134 | 6.157 (Q6_K non-expert weights) |
  | teacher (4-bit) | 5.314 | 5.323 |

  The PyTorch model matches llama.cpp closely enough to train against.
- **Teacher:** the 4-bit reference `UD-Q4_K_XL`, run locally. Its experts were dequantised to BF16 and its other weights were BF16. No API was used.
  - It stored the top-32 token ids and log-probabilities (full-vocabulary softmax) for every training position: 3.15M tokens in 36 min (1,600 tok/s).
  - The 16 GB of saved Part 11c reference logits cover only the evaluation texts, so they were not used for training.
- **Loss:** KL(teacher ‖ student) over the teacher's top-32 tokens plus one "rest of vocabulary" bucket, at every position.
- **Training data:** 19.3M tokens were prepared (`prep_data.py`), all from *train* splits.

  | source | licence | used as |
  |---|---|---|
  | Python 3.12 standard library | PSF | code |
  | CodeAlpaca-20k | CC BY 4.0 | chat |
  | MBPP train | CC BY 4.0 | chat |
  | UltraChat-200k `train_sft` | MIT | chat, model's template, thinking off |
  | WikiText-103 train | CC BY-SA 3.0 | text |

  - Contamination filter: any document sharing a stripped line of 40 characters or more with HumanEval (prompts, solutions, tests), the WikiText-2 test file or the held-out code file was dropped. That removed 14 documents.
  - The run used the first **3,072 rows × 1,024 tokens (3.15M tokens)** of the shuffled set, a random mix of all sources.
  - 66 held-out rows (22 code, 22 chat, 22 wiki) were used for validation.
- **Optimiser:**
  - Adam, lr 1e-3 on `s`, betas (0.9, 0.95), 30-step warmup, then cosine decay to 0.
  - 384 steps × 8 rows × 1,024 tokens, with gradient checkpointing.
  - **34 s per step, 3 h 45 min in total**, ~29 GiB of GPU memory.
- **Export:** `export_scales.py` writes the trained scales, rounded to fp16, into a copy of the GGUF.
  - Only the 2-byte scale of each block changes.
  - The script then checks that all **8.25 GB of code bytes** and every other tensor are byte-identical to the original.
  - A dry run that wrote back the original scales reproduced the original files exactly (`cmp`).
  - The n-gram table shard is unchanged and shared.
- **Evaluation:** exactly as in Part 11c: same files, flags and scripts, IQ4_NL table on SSD, the same saved reference logits for KL. "Before" is Part 11c's `ours GPTQ Q2_0 + IQ4_NL` row.

## Training statistics

| step | held-out KL to teacher (top-32 + rest) | held-out same top token |
|---|---|---|
| 0 (GPTQ scales) | 0.577 | 76.2% |
| 96 | 0.273 | 80.9% |
| 192 | 0.252 | 81.3% |
| 288 | 0.244 | 81.7% |
| 384 | 0.243 | 81.7% |

- Mean training-batch KL: 0.365 over steps 1-40, then 0.269 (41-100), 0.241 (101-200), 0.229 (201-300) and 0.226 (301-384).
- Most of the gain came in the first ~100 steps (~0.8M tokens). The last quarter added almost nothing.
- **The scales barely move:**
  - 488M of the 503M fp16 scales changed;
  - the mean absolute relative change is **0.82%**;
  - the largest change is ±14% (|s| ≤ 0.128).
- Raw data: `p11e/results/train_hist.json` and `train.log`.

## Results: Spark (one GB10, llama.cpp, table on SSD)

| build | WikiText-2 ppl | KL wiki / code | same top token wiki / code | HumanEval | decode tok/s | prompt tok/s | RAM steady (GPU + host) |
|---|---|---|---|---|---|---|---|
| ref UD-Q4_K_XL (~4.9 bpw experts) | 6.196 | 0 / 0 | 100% / 100% | 154/164 | 56.7 | 2,364 | 24.5 GiB |
| unsloth UD-IQ2_XXS (2.47 bpw) | 6.541 | **0.263 / 0.155** | **80.6% / 91.9%** | **152/164** | 70.8 | 2,327 | 13.6 GiB |
| ours GPTQ Q2_0 (2.25 bpw), before | 7.109 | 0.414 / 0.253 | 75.4% / 89.9% | 140/164 (135-145 across 11c table variants) | 70.5 | 2,411 | 13.1 GiB |
| **ours GPTQ Q2_0 + repaired scales (2.25 bpw)** | **6.203** | **0.292 / 0.188** | **79.0% / 91.0%** | **147/164** | 70.6 | 2,360 | 13.1 GiB |

- Standard errors: KL ±0.005 (wiki) and ±0.004 (code); perplexity ±0.07-0.09; same-top ±0.2-0.4 points.
- The repaired file has the same size and the same speed: the format is unchanged, and only scale values differ.
- Memory is the same: 10.9 GiB GPU + ~2.2 GiB host at steady state, and the same ~21.8 GiB load-time peak as Part 11c.
- SSD traffic is also the same: 540 KB per token on a cold code request, 0 warm.

## Results: Mac (M5 Max, llama.cpp Metal)

| build | HumanEval | RSS peak | decode tok/s, back to back (2 runs each) |
|---|---|---|---|
| ours before | 138/164 *(Part 11c)* | 14.0 GiB | 76.5 / 75.6 |
| **ours repaired** | **146/164** | 13.9 GiB | 76.7 / 75.6 |
| unsloth UD-IQ2_XXS | 151/164 *(Part 11c)* | 14.9 GiB | n/a |
| ref UD-Q4_K_XL | 153/164 *(Part 11c re-run)* | 26.5 GiB | n/a |

- The repaired file was copied to the Mac, with sha256 checked.
- The repaired build passes **146/164 on the Mac and 147 on the Spark**, against 138 and 140 before.
- Decode speed is the same before and after when measured back to back.
- These speeds (~76 tok/s) are lower than a Part 11c re-run earlier the same day (99 tok/s), for both builds alike. The laptop's state was different: another idle llama-server was holding a second model in memory during this run.

## What this means (honest verdict)

1. **The repair helps a lot, at no cost in size or speed.**
   - Retraining only the scales on ~0.8-3M tokens (~1-4 GPU-hours on one GB10) cut the KL to the 4-bit model by **29% on wiki** (0.414 → 0.292) and **26% on code** (0.253 → 0.188).
   - The same-top-token rate rose by 3.6 points.
   - HumanEval rose by 7-8 problems on both machines, above the 135-145 spread we saw across near-identical builds in Part 11c.
   - The 2-bit codes are byte-identical, and the file still loads in stock llama.cpp.
2. **It closes most of the gap to unsloth's UD-IQ2_XXS, but not all of it**: about 80% of the wiki-KL gap, 66% of the code-KL gap and 7 of 12 HumanEval problems.
   - unsloth still leads on KL (0.263 / 0.155 vs 0.292 / 0.188) and on HumanEval (152 vs 147; Mac 151 vs 146), and spends 10% more expert bits (2.47 vs 2.25 bpw).
   - At ~2 bits the format and the bit allocation still matter. A scale-only repair moves the weights by <1% on average and cannot move a weight to a different grid level.
3. **The perplexity result needs a caveat.** Wiki perplexity fell to 6.20, equal to the 4-bit reference (6.196) and better than unsloth (6.54).
   - The training mix included WikiText-103 *train*. Its articles are different from the test articles, but its formatting is the same (the ` @-@ ` tokens and headings).
   - Part of the perplexity gain is therefore probably style fit. The KL numbers, which compare with the teacher token by token, are the better measure here, and they still put us behind unsloth.
4. **Cheap:**
   - the teacher was local and ran in 36 min;
   - training took 3.7 h, though ~1 h would have captured most of the gain;
   - no API spend.
   The same recipe should apply directly to any GGUF type whose blocks have a free-standing fp16 scale (`Q2_0`, `Q4_0`, `Q8_0`, the super-block `d` of the K-quants).
5. **unsloth's UD-IQ2_XXS was not repaired.** Its IQ2_XXS, IQ2_XS and IQ2_S blocks store E8-lattice codebook indices with **4-bit integer sub-block scales** under one fp16 scale per 256 weights.
   - Freezing the codes would leave either one trainable fp16 scale per 256 weights, or 4-bit sub-scales that need a straight-through estimator and re-quantisation.
   - We also have no PyTorch dequantiser for the IQ2/IQ3 grids. We did not attempt it. Repairing a better format is the obvious next step: our GPTQ into an IQ2-type format plus this repair, or Part 11b's usage-based mixed precision plus this repair.

## Not done / limits

- One run and one seed. We swept no learning rate and no token count.
- The teacher is the 4-bit build, not BF16, so the student learns to copy the 4-bit model.
- No Block-AP stage, and no LoRA.
- No repair of the non-expert Q6_K weights or of the MTP layer.
- HumanEval was run once per machine, greedy, with thinking off.
- Training used only 3.15M of the 19.3M prepared tokens. The held-out loss had flattened by then.

## Files (Part 11e, `p11e/`)

- `p11e_model.py`: Qwen4 in PyTorch with frozen `Q2_0` experts and trainable scales, BF16 teacher experts, and the memory-mapped n-gram table.
- `prep_data.py`: training data and contamination filter. `validate.py`: checks against llama.cpp.
- `teacher_logits.py`: the teacher's top-32 predictions. `train.py`: scale-only KL training.
- `export_scales.py`: writes the scales into the GGUF and verifies that the codes are identical.
- `chain_teacher.sh`, `chain_train.sh`: job chains. Evaluation reuses Part 11c's `eval.sh` and `mac_eval.sh`.
- `results/`:
  - training history and log;
  - data summary;
  - export check;
  - Spark evaluation (perplexity, KL, bench, HumanEval, memory, SSD);
  - Mac evaluation (HumanEval, bench, back-to-back bench).
- No weights, logits or datasets are committed.

Third-party: Qwen4-35B-A3B (Apache-2.0); transformers (Apache-2.0); flash-linear-attention (MIT); CodeAlpaca-20k and MBPP (CC BY 4.0); UltraChat-200k (MIT); WikiText-103 (CC BY-SA 3.0); Python standard library (PSF).
