# Part 12, pilot, draft: Mac lane (an M5 Max laptop, 48 GB)

Status: **pilot, draft**. Single runs, one seed, one machine. Measured numbers are marked *measured*. Numbers taken from model cards are marked *quoted*.

Goal: add an Apple Silicon laptop as a third test machine next to the two GB10 Sparks.

1. Set it up and measure its memory bandwidth.
2. Record Qwen4-35B-A3B MLX baselines. These are the reference for Part 11c, where very-low-bit builds are made on the Sparks and tested here.
3. Re-check the Part 6d finding (a CPU drafter that stays in cache does not cost GPU bandwidth) on a different SoC.

## Machine and setup

- **Hardware:** Apple M5 Max (6 performance + 12 efficiency CPU cores, 40-core GPU), 48 GB unified memory, macOS 27.0.1, on mains power for every heavy step. The scripts poll `pmset` and pause on battery.
- **Performance core L2:** 16 MB, shared by the 6 cores. Each 6-core efficiency cluster has 8 MB.
- **Software:** a `uv` venv with Python 3.12, MLX 0.33.0, and mlx-lm from the open Qwen4 pull request (ml-explore/mlx-lm#2140, 0.32.3.dev34). Released mlx-lm 0.32.2 does not know `qwen4_moe`.
- **Limits:** MLX memory limit 36 GiB, wired limit 34 GiB. Jobs ran at `nice` 5-10.
- **Downloads** went straight to the laptop over its 6 GHz Wi-Fi with `hf download`, pinned to the listed revisions:
  - 4-bit: 29.8 GB in 166 s (178 MB/s)
  - oQ2.5e: 26.6 GB in 126 s (209 MB/s)
  - 3-bit: fetched on a Spark (24.3 GB in 90 s over its 10 GbE) and then copied across the LAN at about 167 MB/s, before we switched to direct downloads.

## 1. Memory bandwidth and matmul (measured, `bench_bw.py`)

| test | M5 Max (MLX GPU) | GB10 (for reference, earlier parts) |
|---|---|---|
| GPU read stream, 8 GiB bf16 (`sum`) | **573 GB/s** median (582 best) | 234-243 GB/s |
| GPU read stream, 2 GiB | 553-560 GB/s | |
| GPU copy, 8 GiB (read + write) | 549 GB/s | |
| GPU read, 256 MiB | 433 GB/s (launch overhead shows) | |
| 4-bit quantised matvec, 16k x 16k, batch 1 | 372 GB/s effective | |
| fp16 / bf16 GEMM 8192³ | 61 / 61 TFLOPs | |
| fp32 GEMM 8192³ | 43 TFLOPs (MLX default path; we did not check which precision it uses internally) | |
| CPU DRAM stream (`cpu_drafter_mac stream`), 5 / 6 / 12 threads | 289 / 301 / 268 GB/s | 49 / 116 GB/s (5 / 10 X925 threads) |

The laptop's GPU reads memory **about 2.4x faster** than a GB10. Its CPU alone can pull nearly 300 GB/s.

## 2. Qwen4-35B-A3B baselines (measured, `bench_qwen.py`)

Builds tested. All are Apache-2.0 and quantised from `Qwen/Qwen4-35B-A3B`. Every build carries the model's 20B-parameter n-gram embedding table. Only text was tested; vision and MTP weights are dropped at load.

- **mlx-community/Qwen4-35B-A3B-3bit-text** @4516e87: uniform affine 3-bit, group 64 (3.5 bits per weight)
- **mlx-community/Qwen4-35B-A3B-4bit-text** @a273992: uniform affine 4-bit, group 64 (4.5 bits per weight)
- **mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp** @e30d235: oMLX "oQ" mixed precision with an importance matrix. Routed experts are mostly 2-bit, sensitive tensors get 3/4/8-bit, and the n-gram table is 4-bit. The card quotes 3.31 bits per weight without the n-gram table and 3.92 for the whole checkpoint.

Protocol (the same for every build):

- **Decode and prefill:** `stream_generate`, 128 greedy tokens after a 256-token or 4,096-token WikiText prompt. Each run follows one warm-up run.
- **Perplexity:** WikiText-2 test set, 40 chunks of 2,048 tokens. Only the second half of each chunk is scored (40,960 tokens), the same protocol as `llama-perplexity` in Part 11.
- **HumanEval:** all 164 problems, pass@1, greedy, thinking off, at most 1,024 new tokens. The prompt and code extraction are identical to Part 11's harness. Tests run in a `sandbox-exec` profile with no network, 15 s per problem.

| build | on disk | resident weights | peak mem (4K ctx / ppl) | decode tok/s @256 | decode tok/s @4K | prefill tok/s @4K | WikiText-2 ppl | HumanEval pass@1 |
|---|---|---|---|---|---|---|---|---|
| 4bit-text | 31.3 GB | 31.3 GB | 33.4 / 34.9 GB | 82.2 | 80.0 | 4,071 | **7.30** | **148/164 (90.2%)** |
| oQ2.5e-mtp | 27.8 GB | 26.4 GB | 28.6 / 30.0 GB | 80.7 | 73.7 | 4,166 | **6.94** | **145/164 (88.4%)** |
| 3bit-text | 24.3 GB | 24.3 GB | 26.5 / 27.9 GB | 88.5 | 80.0 | 3,989 | 11.53 | 117/164 (71.3%) |

What it shows:

- **Uniform 3-bit breaks the model.** Perplexity jumps from 7.3 to 11.5 and HumanEval falls by 19 points.
- **The mixed-precision oQ build is smaller than 3-bit uniform**, if you leave out its 4-bit n-gram table. It still matches 4-bit: perplexity is slightly lower (6.94 vs 7.30) and HumanEval is 3 problems lower, which is within noise for one greedy run.
- The oQ card *quotes* the same pattern from its own harness (oMLX, thinking off): HumanEval 90.9 for oQ2.5e vs 62.2 for plain 3-bit.
- **Why the floor is high:** for a 35B-total-parameter model these builds are large, at 24-31 GB. The 20.5B-parameter n-gram table alone is 11.9 GiB at 4-bit, so it sets a floor on size. Part 11c should count it separately and consider keeping it on SSD and reading it with mmap, as some community builds already do.
- **Decode speed hardly changes with bit width** (74-88 tok/s), so decode on this machine is not limited by weight bytes. At about 3B active parameters, 573 GB/s would allow a few hundred tok/s from bytes alone, so per-token overheads dominate (MoE routing, many small kernels, the n-gram lookups). This was not profiled. The oQ build is about 8% slower at 4K, probably because of its mixed-bit kernels.
- **Memory:** the 4-bit build peaks at about 35 GB, close to our 36 GiB cap, so it is the largest uniform build that fits comfortably on a 48 GB laptop. 6-bit (45 GB) does not fit.

The loader needed one fix for oQ builds. Their n-gram table shards are already affine-quantised but still carry the source checkpoint's per-table fp8 `weight_scale` (1.0 here), and the mlx-lm pull request then tries to read the shards as fp8. `bench_qwen.py` folds that scale into the affine scales and biases before mlx-lm's `sanitize`. It does nothing for plain builds.

## 3. Part 6d cross-check: does a CPU drafter in cache slow the GPU? (measured, `xcheck_6d.sh`)

Setup:

- **CPU job:** `cpu_drafter_mac.c` is Part 6d's `cache-tricks/cpu_drafter.c` ported to macOS. It is unchanged except that pinning is replaced by `QOS_CLASS_USER_INTERACTIVE`, since macOS has no affinity API. It runs on synthetic weights with exactly model B's shapes (`make_synth.py`): 4.8 MB of 2-bit weights plus a 3.7 MB int8 head. The output tokens are meaningless, but the bytes and work per token match.
- **GPU job:** an MLX read stream over 2 GiB, timed in 1 s windows for 8 s while the CPU job runs.

Drafter speed alone (128 steps): 5 threads 125 µs/token (8.0k tok/s), 6 threads 118, 12 threads 115. One P-cluster already beats five GB10 X925 cores (156 µs).

| CPU job | GPU read GB/s | change | CPU job alone → with GPU stream |
|---|---|---|---|
| none (3 runs) | 559.3 / 559.5 / 561.7 | n/a | n/a |
| drafter, 5 threads | **563.5** | **0%** | 7,749 → 7,528 tok/s |
| drafter, 6 threads | 536.4 | −4% | 7,404 → 7,126 tok/s |
| drafter, 12 threads | 533.3 | −5% | 7,858 → 7,186 tok/s |
| DRAM stream, 5 threads | 442.3 | −21% | 289 → 159 GB/s |
| DRAM stream, 6 threads | 447.6 | −20% | 301 → 169 GB/s |
| DRAM stream, 12 threads | 471.5 | −16% | 268 → 140 GB/s |

**The 6d result holds on Apple Silicon:**

- A drafter that stays in cache on five performance cores costs the GPU no bandwidth. Using every core costs about 4-5%, the same as GB10's −4% at 10 threads.
- A CPU job of similar size that streams from DRAM costs the GPU 16-21%. On GB10 it cost 9% at 5 threads and 25% at 10. The laptop's CPU pulls far more DRAM bandwidth on its own (about 290 vs 49 GB/s at 5 threads), so it contends harder.
- Here both sides lose when they share DRAM: the CPU stream drops by about 45%.
- Caveats: one run each; no pinning, so the scheduler chooses cores; synthetic weights.

## Files

- `bench_bw.py`: GPU bandwidth, matmul and quantised-matvec microbench. With `--seconds N` it runs as the GPU stream for the interference test.
- `bench_qwen.py`: speed, perplexity and HumanEval harness, including the oQ loader fix.
- `cpu_drafter_mac.c`, `make_synth.py`, `xcheck_6d.sh`: the 6d cross-check.
- `results/`: JSON for every number above. HumanEval per-task pass/fail is in `*/he_summary.json`.

No weights or datasets are committed. The three MLX builds remain on the laptop for Part 11c.

## Next (for Part 11c)

- Use the 4-bit build (7.30 / 90.2%) and oQ2.5e (6.94 / 88.4%) as reference points.
- Count the n-gram table separately from the transformer bits.
- Test 0.8-1.8 bit builds made on the Sparks with this same harness and protocol.
