# Memory: GPU bandwidth, GPU latency, host↔device copies, CPU STREAM

## GPU DRAM bandwidth

Results for footprints of 64 MiB to 16 GiB per array, i.e. well past the 24 MiB L2. Unit is GB/s (10^9 bytes/s).

| Kernel | Bytes counted per element | node-a | node-b |
|---|---|---|---|
| read (`__ldg` float4, sum-reduce) | 1x | **234-241** | **234-243** |
| write (float4 store) | 1x | 194-198 | 193-198 |
| copy (`b[i] = a[i]`) | 2x | 213-217 | 213-217 |
| triad (`c = a + s*b`) | 3x | 213-219 | 214-219 |
| `cudaMemcpyAsync` D2D | 2x | 220-236 | 219-234 |

The nominal figure is **273 GB/s** (256-bit LPDDR5X at 8,533 MT/s, per NVIDIA). A read-only stream reaches **86-89%** of it.

Raw data: `data/node-*/membw.jsonl`. Source: `bench/membw.cu`.

### Why other people report ~205 GB/s

Results depend on the access pattern. **Read-only streams are the fastest, writes are the slowest, and mixed read/write patterns fall in between.**

- nvfp4bench's `--bandwidth` STREAM-triad probe shows **200-213 GB/s** across several units ([t/373618](https://forums.developer.nvidia.com/t/373618), replies). Our own triad gives **213-219 GB/s**, so we roughly agree on triad.
- The ~235 GB/s "sustained sequential GPU read" quoted in [t/386823](https://forums.developer.nvidia.com/t/386823), and the 231 GB/s Chips and Cheese figure quoted there, match our **read** kernel.
- parallelArchitect's `uma_bw` probe reports 161 GB/s read and 116 GB/s write at idle ([t/367851](https://forums.developer.nvidia.com/t/367851)). That probe uses `ld.global.cg` and `st.global.cs` on a 4 GB buffer on driver 580.142. We have not reproduced it, and the difference from our numbers is not explained.

For a memory-bound decode workload, which mostly streams weights, the **read** figure is the relevant ceiling.

### Method

- Grid: 48 SMs x 8 blocks, 512 threads each, grid-stride loop, 16-byte (`float4`) accesses, `cudaMalloc` buffers.
- Repetitions: 200 (≤64 MiB), 20 (≤1 GiB) or 5 (larger). Best of 3 timed batches (CUDA events). The result is total bytes counted divided by time.
- "MiB" is the size of each array; triad touches three arrays.
- The read kernel accumulates the loaded values and conditionally stores them, so the loads can't be eliminated.

### L2

`cudaDevAttrL2CacheSize` = 25,165,824 B. Reads at 4-16 MiB footprints run at 1.0-1.6 TB/s, i.e. they are served from L2. Writes at 16 MiB already run at DRAM-like rates (236-247 GB/s).

## Host↔device copies (1 GiB)

| Path | node-a | node-b |
|---|---|---|
| `cudaMemcpy` H2D / D2H, pinned host buffer | 59.2 / 59.2 | 59.2 / 59.2 |
| `cudaMemcpy` H2D / D2H, pageable host buffer | 59.5 / 59.5 | 59.5 / 59.4 |
| GPU kernel reading **pinned** host memory directly | **225.4** | **207.7** |
| GPU kernel reading **pageable `malloc`** memory via ATS | 163.9 | 164.0 |

On GB10, host and GPU memory are the same physical LPDDR5X. A `cudaMemcpy` between them goes through a copy engine at about 59 GB/s. **A kernel that reads the host buffer directly reaches 208-225 GB/s**, about 3.5-3.8x faster. Loaders that upload weights with `cudaMemcpy` may therefore get much more speed from an SM-copy kernel. We have not tested this in a real loader.

## GPU pointer-chase latency

A single thread follows a random cyclic permutation (128 B nodes), 200,000 dependent loads per run. Unit is ns per load. Raw data: `data/node-*/gpu-latency.jsonl`. Source: `bench/latency.cu`.

| Footprint (`cudaMalloc`) | node-a | node-b | Comment |
|---|---|---|---|
| 16 KiB | 19 | 19 | L1 |
| 128 KiB - 8 MiB | 110-139 | 110-141 | L2 |
| 16 MiB | 190 | 188 | L2, partly missing |
| 32 MiB | 315 | 313 | past L2 |
| 256 MiB - 4 GiB | 386-464 | 391-475 | DRAM |

| Allocation type, 1 GiB / 4 GiB footprint | node-a | node-b |
|---|---|---|
| `cudaMalloc` | 403 / 464 | 399 / 475 |
| `cudaMallocManaged` | 419 / 412 | 410 / 424 |
| plain `malloc`, accessed via ATS | **1,116 / 1,287** | **1,136 / 1,326** |

- **Random GPU access to pageable `malloc` memory costs about 3x more than `cudaMalloc` memory** (1.1-1.3 µs per access). A likely explanation is TLB misses on 4 KiB host pages; we did not verify the cause. Do not put GPU random-access data structures in pageable memory.
- With `cudaMalloc`, a 4 KiB stride over 4 GiB costs the same as a 128 B stride (464-467 ns), so we see no 4 KiB-granularity TLB penalty there.
- The 64 KiB and 2 MiB stride rows in the raw data touch too few distinct lines to leave L2, so they don't measure DRAM latency. Ignore them.
- The `clk_mhz_attr` field (2,418) is the device attribute, not the live clock. Live-clock cycle counts are also recorded (`cycles`).

## CPU STREAM (OpenMP, 1.6 GB arrays)

Raw data: `data/node-*/cpu-stream.jsonl`. Source: `bench/cpustream.c` (gcc `-O3 -march=native -fopenmp`, best of 6).

| Threads | node-a copy / triad | node-b copy / triad |
|---|---|---|
| 20 (all cores, `spread`) | 124 / 121 | 124 / 120 |
| 10 x X925 (cores 5-9, 15-19) | 118 / 115 | 117 / 117 |
| 10 x A725 (cores 0-4, 10-14) | 124 / 120 | 124 / 121 |
| 1 x X925 (core 9) | 49 / 45 | 49 / 45 |
| 1 x A725 (core 2) | 47 / 44 | 47 / 44 |

- The CPU cores together reach about **120-124 GB/s**, about 45% of the DRAM's nominal bandwidth. One cluster of 10 cores already gets close to that.

Single-thread pointer chase (64 B nodes, random cycle; ns):

| Footprint | X925 (core 9) | A725 (core 2) |
|---|---|---|
| 32 KiB | 1.0 | 1.4 |
| 1 MiB | 3.9 | 5.3-5.4 |
| 8 MiB | 5.7-5.8 | 6.5-6.9 |
| 64 MiB | 59-60 | 116 |
| 1 GiB | 137-138 | 161 |

This is STREAM-style source with our own timing loop, not the official STREAM binary. Arrays are first touched in parallel.
