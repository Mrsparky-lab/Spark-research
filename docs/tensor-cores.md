# Tensor-core throughput (warp-level `mma.sync`, sm_121a)

## Summary

| PTX form (all `mma.sync.aligned`, row.col) | SASS emitted | Dense TFLOPS (8-16 warps/SM) | 4 warps/SM |
|---|---|---|---|
| `kind::mxf4nvf4.block_scale.scale_vec::4X` m16n8k64, e2m1, ue4m3 scales (NVFP4) | `OMMA.SF.16864...UE4M3.4X` | **497.0** | 464.1 |
| `kind::mxf4.block_scale.scale_vec::2X` m16n8k64, e2m1, ue8m0 scales (MXFP4) | `OMMA.SF.16864...E8` | **497.0** | 464.1 |
| plain FP8 m16n8k32 `.f32.e4m3.e4m3.f32` | `QMMA.16832.F32.E4M3.E4M3` | **248.6** | 232.2 |
| plain FP8 m16n8k32 with **f16** accumulate | `QMMA.16832...` | **250.7** | n/a |
| `kind::f8f6f4` m16n8k32 e4m3 (no block scale) | `QMMA.16832.F32.E4M3.E4M3` | **248.6** | 232.2 |
| `kind::mxf8f6f4.block_scale` m16n8k32 e4m3, unit ue8m0 scales | `QMMA.SF.16832.F32.E4M3.E4M3.E8` | **248.5** | 232.1 |
| `kind::mxf8f6f4.block_scale` m16n8k32 **e2m1** (FP4, one value per byte) | `QMMA.SF.16832.F32.E2M1.E2M1.E8` | **248.5** | 232.0 |
| INT8 m16n8k32 s8.s8.s32 | `IMMA.16832.S8.S8` | **248.9** | 232.3 |
| BF16 m16n8k16, f32 accumulate | `HMMA.16816.F32.BF16` | **124.4** | 116.1 |
| FP16 m16n8k16, f32 accumulate | `HMMA.16816.F32` | **124.4** | 116.1 |
| FP16 m16n8k16, f16 accumulate | `HMMA.16816.F16` | **124.4** | 116.2 |
| TF32 m16n8k8, f32 accumulate | `HMMA.1688.F32.TF32` | **62.2** | 58.0 |

FLOPs are counted as 2 x M x N x K per `mma`. The full ladder was run on **node-b only**. Node-a ran only the FP8 (`mxf8f6f4`, unit scale) soak, which started at 250-253 TFLOPS (`node-a/soak-tflops.jsonl`), the same as node-b.

Raw data: `data/node-b/mma-throughput.jsonl`, `data/node-b/mma-latency.jsonl`, `data/node-b/mmaladder.sass`. Source: `bench/mmaladder.cu`.

## What this shows

1. **All FP8 forms run at the same rate on GB10.** The plain FP8 instruction, `kind::f8f6f4` without scales, `kind::mxf8f6f4.block_scale` with unit scales, and FP8 with f16 accumulate all reach 248-251 TFLOPS. Their single-chain latencies are also the same: 11.5-11.8 ns. These forms compile to different SASS (`QMMA` vs `QMMA.SF`), so the test really did exercise different instructions.

   Some kernel code and discussions written for consumer Blackwell (sm_120) assume that the plain FP8 `mma.sync` runs at half the rate of the block-scaled form, and recommend issuing the block-scaled form with unit scales instead. **On GB10 (sm_121a) we see no such difference.** We did not test sm_120 hardware, so we can't say whether the claim holds there.

2. **The rate steps that do exist are BF16/FP16 → FP8/INT8 (2x) and FP8 → packed FP4 (2x).** Using f16 instead of f32 accumulation gives no speed-up for FP16 or FP8.

3. **FP4 through `mxf8f6f4` (one FP4 value per byte) runs at the FP8 rate**, which is half the packed `mxf4nvf4`/`mxf4` rate. This agrees with the secYOUre/nvfp4bench ladder ([forum t/373618](https://forums.developer.nvidia.com/t/373618)).

4. **The packed FP4 result, 497 TFLOPS, matches the 500 TFLOPS dense figure implied by NVIDIA's "up to 1 PFLOP FP4 with sparsity"**. We did not test sparse `mma.sp`. nvfp4bench reports ~511 dense and ~1014-1022 sparse at "~2.6 GHz under load".

5. **A simple model fits all twelve rows.** At 8 or more warps per SM, every kind takes the same time per instruction (12.65 ns per mma per warp at 8 warps/SM). FLOPs per instruction therefore scale with K, and K x operand storage width is 256 bits in every row: k8 x 32-bit TF32, k16 x 16-bit, k32 x 8-bit, k64 x 4-bit. At the observed ~2.5 GHz this works out to roughly 1,024 (BF16), 2,048 (FP8/INT8) and 4,096 (FP4) dense FLOP per clock per SM. The clock was only sampled a few times during the ladder (`node-b/clk-mma.csv`: 2,418-2,541 MHz), so treat the per-clock figures as approximate.

6. **Occupancy.** With 4 warps per SM (one block of 4 warps per SM, 8 independent accumulator chains per warp), every kind reaches about 93% of its peak. 8 warps per SM is enough to saturate.

## Method

- Each warp holds its A/B fragments in registers and runs `CH = 8` independent accumulator chains. A run is `iters = 20,000` iterations of 8 `mma` instructions. The kernel makes no memory accesses in the loop.
- Grid: `48 x {1, 2, 4}` blocks of 4 warps. One warm-up launch, then best of 5 timed launches (CUDA events).
- Latency mode: 1 block, 1 warp, 8 chains (`./bin/mmaladder 20000 lat`). The reported `ns_per_mma_per_warp` is the per-instruction time with 8 chains in flight, so it is an upper bound on the dependent-issue latency.
- Operand values are constant bit patterns. For the block-scaled kinds the scales are unit (ue8m0 `0x7F`, ue4m3 `0x38`).
- Build: `-gencode arch=compute_121a,code=sm_121a`. With plain `-arch=sm_121a`, nvcc 13.0 also embeds `compute_121` PTX, which rejects the `kind::` instructions. nvfp4bench reports the same problem.

## Caveats

- **Constant operands mean low switching activity.** Power and clocks under real data are likely to be worse than in this test. Treat these figures as issue-rate ceilings, not as achievable GEMM throughput. Real GEMMs on GB10 land well below them. Community examples: CUTLASS NVFP4 356-375 TFLOPS and FP8 188 TFLOPS ([t/359960](https://forums.developer.nvidia.com/t/359960), [t/373618](https://forums.developer.nvidia.com/t/373618)).
- **One unit.** The full ladder was run on node-b only.
- **The BF16 result conflicts with one community measurement.** A run of [mmapeak](https://github.com/ReinForce-II/mmapeak) posted in [t/351993](https://forums.developer.nvidia.com/t/351993) reports **~213 TFLOPS for BF16/FP16**, the same as its FP8 figure (213.7). Its FP4 figure is 427 and its TF32 figure 53.3. Our 124 TFLOPS for BF16/FP16 would be about 0.58x that. On the other rows, mmapeak's numbers are about 0.86x ours, a pattern that could come from a lower clock. We have not run mmapeak, and we haven't found why the BF16/FP16 rows differ. mmapeak uses different shapes, `m16n16k16`/`m32n8k16` for 16-bit types; this may be wmma rather than `mma.sync` m16n8k16, which we have not checked. It's also possible that our m16n8k16 kernel is limited by something other than the tensor pipe. In mmapeak's results TF32:FP16 is 1:4, while ours is 1:2. **Treat our BF16/FP16 figure as unconfirmed until someone reproduces it independently.**

## Update, 31 Dec 2026: an independent run agrees on BF16

Reddit user **logos_flux** ([Voltage Labs](https://voltagelabs.net/lab-reports/gb10-memory-and-setup/)) ran our `bench/` at commit `070b511` on their own GB10 (driver 595.99.02, GPU clock capped at 2,200 MHz) and gave permission to share the figures ([comment](https://www.reddit.com/r/DGX_Spark/comments/1ywukqq/two_dgx_sparks_10_experiments_mostly_negative/19uyb4f0571vn/)):

| | their GB10 at a steady 2,190 MHz |
|---|---|
| BF16 | 107.5 TFLOPS, which is 1,023 FLOP per clock per SM |
| FP8 | 215.0 TFLOPS |
| NVFP4 | 429.7 TFLOPS |
| memory, 1 GiB and up: read / copy / triad | 235-241 / 216-222 / 218-222 GB/s |

- This fits the model above (about 1,024 BF16 FLOP per clock per SM) and scales to our 124 TFLOPS at about 2.53 GHz.
- mmapeak's FP8, FP4 and TF32 figures nearly match theirs at this clock, so that run may have had a similar clock. Its BF16 row is still twice as high, and we do not know why.
- These are ceilings. In a plain PyTorch BF16 matmul (2048² and 4096²) they measured 92.3 and 91.1 TFLOPS. We measured 91 on ours, sustained for 30 seconds at about 2.3 GHz and 69-73 °C with no thermal slowdown.
