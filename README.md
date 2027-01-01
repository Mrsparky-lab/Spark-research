# MrSparky research: making big LLMs run better on small machines (DGX Spark / GB10)

**Status: drafts.** Every part below is a pilot: one run (one seed), on two DGX Spark units, written up the same night it was measured. Numbers are honest but preliminary. Corrections and replications are very welcome.

| Part | Question | Headline (draft) | Folder |
|---|---|---|---|
| 1 | What does the GB10 hardware actually do? | FP8 `mma.sync` runs at full rate (~249 TFLOPS, no "half-rate FP8"); GPU DRAM reads 234-243 GB/s; RoCE 1.44 us; NVMe APST causes ~20 ms read stalls (fix included) | this page, `docs/`, `bench/`, `data/`, `fixes/` |
| 2 | Do the routed experts of a frontier MoE share structure that could be compressed? | No - in DeepSeek-V4.1-Flash the 384 experts per layer behave like independent matrices; expert sharing / shared bases are 2x worse than plain 3-bit rounding | `expert-sharing/` |
| 3 / 3d | Ternary vs normal vs deep-thin vs "random weights + learned switches" (tiny models); 3d repeats ternary vs deep-thin at 4x size, 3 seeds, 4-bit embeddings | Ternary costs ~5% loss at ~10x smaller linear layers; deep-thin tied at this size; supermasks far behind. 3d (77M ternary linear weights, 50M tokens, 3 seeds): deep-thin 32x448 is clearly behind 8x896 (val 2.016 vs 1.835, seed spread ±0.007; gap shrinking but still 0.18 nats), trains 1.6x slower and saves only 2 MB of a 19.5 MB whole model; no MobileLLM-style win at this scale and budget | `small-models/` |
| 3b / 3c | Seed-generated weights (SeedLM-style), post-training, on the Part 3 dense model; 3c adds calibrated baselines | 3b: no gain over plain RTN at 3.5-4.5 bits, better than RTN at 2.2-2.6 bits (1.80 vs 1.97 at 2.57 bits). 3c: that win does not survive a calibrated GPTQ-style baseline (1.74 at 2.56 bits, 1.77 at 2.28 vs seed 1.96); used inside GPTQ, the seed code keeps a small edge (1.69 vs 1.74 at ~2.57 bits; -0.03 to -0.04 nats) at 20-40x encode time; seed-on-residual and HQQ-style add nothing; the ternary-trained model (1.71 at 1.6 bits) still beats every post-training variant below 3 bits | `seed-weights/` |
| 4 | Can a small model handle most tokens and "recall" a big one only when needed? | Small agrees with big on 69% of tokens (80% code); single-token recall needs too many calls; draft-and-check matches big quality at 0.15-0.2 big passes/token; dense weights on SSD too slow | `recall-on-demand/` |
| 5a | Can a model keep its knowledge in a big table on SSD, with only the index in cache/RAM? | A 1M-row memory-table model matched/beat the dense baseline (val loss 1.611 vs 1.621-1.625) at equal compute per token but ~3.9x training time; serving the table straight from SSD is exact but ~9x slower (IOPS-bound, ~1 MB/token, 4.6x page over-read); 3 MB index fits in cache; needs a RAM cache for hot rows (top 10% of rows take ~90% of hits) | `ssd-memory/` |
| 5c / 5d / 5e / 5f | Measured RAM cache tier in front of the SSD table (5d corrects 5c); 5e moves the hit test and hot rows to the GPU side | On a fully trained table model (5d), 10% of the table in RAM removes ~89% of SSD reads and 25% removes ~98% (5c's "5% removes 98%" came from an under-trained model and does not hold); with 25% cached and a faster C cache path, decode is 793 tok/s at batch 1 and 8,578 at batch 32 (×3.5 / ×11 over no cache, 0.8× / 0.73× of all-in-RAM); the new path matches 5a's RAM path at 100% hits (980 vs 967 tok/s); co-access packing cuts page over-read 21-24%. 5e: with the hit test on the GPU and misses read from SSD into a unified buffer the GPU reads in place, hits no longer cost a host round trip; 25% hot gives 1,032 tok/s at batch 1 (0.89× of the table in GPU memory) and ~10.3k at batch 32 (still SSD-bound: 0.53× of the old GPU reference, 0.42× of a faster gather-first GPU path found here); prefetch from an earlier layer finds only ~1/8-1/4 of the cold rows and hurts batch 1 when the cache is large. 5f: reading all of a step's misses at once through io_uring (idea from strata-relic) instead of a 16-thread pread team makes the same misses 1.8-3.1x faster at batch 32; 25% hot goes from 0.39x to 0.69x of the GPU table at batch 32 (like-for-like re-run; 19.1k tok/s) and stays at ~0.94x at batch 1; read-ahead and a two-stream split still lose; all runs token-exact | `ssd-memory/` |
| 6 | What can live in the caches? | A cache-resident ternary drafter on the CPU runs ~6.4k tok/s with zero measured impact on GPU memory bandwidth; a full decode megakernel beats CUDA graphs and separate launches; L2 pinning weak; vocab shortlist only for drafters | `cache-tricks/` |
| 7 | An "apprentice": a small model answers, defers to a big one when unsure, and learns from the big one's answers overnight | Nightly fine-tuning (0.5B learning from 14B) raised draft-and-check tokens per big pass ~7% over 6 days with no forgetting (low LR), ~15% when logging everything but with drift; aggressive fine-tuning wrecked it; deferral rate falls because the apprentice gets overconfident, not because it got better; no move towards independence at this scale. **7b:** explain-then-answer training and LoRA (r=16/64) did not beat gentle full fine-tuning, and LoRA forgot more; a temperature fix does not repair the gate, but acceptance against the big model tracks real skill; at a matched quality target the trained apprentice still defers 81-83% vs 88% untrained | `apprentice/` |

**Want to help?** Known limits and the things we would like checked are in [CONTRIBUTING.md](CONTRIBUTING.md).

### Later parts (drafts, one line each; details and caveats in each folder)

| Part | Question | Headline (draft) | Folder |
|---|---|---|---|
| 5b | How does DeepSeek-V4.1-Flash really use its experts? | Recency beats popularity: a 10% cache of recently used experts gets 72% hits, a fixed 10% hot set 38% | `expert-usage/` |
| 8 | Would a CPU drafter or one big GPU kernel speed up DeepSeek? | No: checking an extra token costs 3.4-4.1 ms, and only about 2 ms of overhead per round can be removed | `deepseek-speedups/` |
| 9 | Can tuning speed up DeepSeek on two Sparks? | Slightly: +3.0% on code, +3.8% on chat | `deepseek-tuning/` |
| 10 | A small hybrid model built from what won earlier | First look at tiny scale, one seed per model | `architecture-v0/` |
| 11, 11d | Qwen3.8-Flash-Next at about 2 bits on one Spark, and which engine to use | The same file runs at 41 tok/s in llama.cpp and 89-104 on code in the best engine with guess-ahead | `qwen38-2bit/` |
| 11c, 11e | Qwen4-35B-A3B at about 2 bits with its word table on SSD, and a scale-only repair | About 13 GiB on one Spark at 70 tok/s; the repair cut KL on wiki/code from 0.414/0.253 to 0.292/0.188 | `qwen4-2bit/` |
| 12 | What does an M5 Max laptop do? | Baselines for the Mac | `mac-m5max/` |
| 13, 13c | A 1.1T model (Ergo) at 1.6 bits on two Sparks | 210.5 GiB, HumanEval 151/164 against 156 for the original on a hosted API, about 16 tok/s on code | `ergo-1.6bit/`, `ergo-two-node-engine/` |
| 15 | Which 1-2.5-bit expert formats work best today? | EXL3's trellis: 2.54-bit experts score the same as 4 bits (154/164) at 74 tok/s | `low-bit-formats/` |
| **20** | Can a better format go below 2 bits? | Our "band" format puts more bits where experts are used most. With **1.5-bit experts** Qwen4 is 9.1 GB (without its word table) and scores 149/164 against 151 for 4 bits, thinking off: no measurable loss on this easy test. **1.0 bit is clearly worse (137).** Damage is proven lower than EXL3 2.04 on code and thinking text at 2.0 bits only; at 1.5 bits it is slightly higher | [`format-search/`](format-search/README.md) |
| 20: build speed | Can we build it faster? | 28 instead of 48 minutes, with matching damage | [`format-search/build-speed/`](format-search/build-speed/README.md) |
| 20: Mac | Does it run on a MacBook? | Yes: 1.5 bits at 87 tok/s, or 203 on code and 89 on prose with guess-ahead. Strict coding tests: 142/164 against 146 for 4 bits, within noise | [`format-search/mac/`](format-search/mac/README.md) |
| 20: hosted | What does the original score? | 16-bit 154 and 154, 8-bit 151, 4-bit 154 and 152. Two runs of the same model differ on 8 problems | [`format-search/hosted-reference/`](format-search/hosted-reference/README.md) |
| 20: prior art | What was already known? | The ingredients were; we found no earlier example of our combination | [`format-search/PRIOR-ART.md`](format-search/PRIOR-ART.md) |
| 21 | Where does the time go when a model reads and writes? | Desk study: guess-ahead is the best lever for writing, not smaller experts | [`reading-writing/`](reading-writing/README.md) |

Licence: MIT (code and our results). Third-party models/datasets keep their own licences - see `ACKNOWLEDGEMENTS.md`.

---

# Part 1 - DGX Spark / GB10: measured hardware characterisation

These are microbenchmark measurements from two NVIDIA DGX Spark (GB10) units connected back to back with ConnectX-7. All raw data, the benchmark sources and the scripts are included.

This is the first part of a larger project on running large mixture-of-experts models on GB10. This part only establishes what the hardware actually does; the later parts build on it.

**Status: draft.** Everything below was measured on one evening (27 Dec 2026) on two units with one driver version (580.196.07). It was not repeated across days, units or drivers. Please treat it as one data point, and send corrections.

## Headline results

"Measured" means measured by us, on these two units, using the code in `bench/`. Spec figures are NVIDIA's. Community figures are other people's published numbers. We have **not** verified them; the links go to the source.

| Area | Measured (this repo) | Spec / nominal | Community (unverified) | Notes |
|---|---|---|---|---|
| Packed FP4 `mma.sync` (`mxf4nvf4` 4X / `mxf4` 2X, m16n8k64) | **497 TFLOPS** dense | 1,000 sparse (NVIDIA), i.e. 500 dense | ~511 dense, ~1,014-1,022 sparse ([t/373618](https://forums.developer.nvidia.com/t/373618)); 427 ([t/351993](https://forums.developer.nvidia.com/t/351993), mmapeak) | register-resident, node-b only |
| FP8 e4m3 `mma.sync`: plain, `kind::f8f6f4`, unit-scale `mxf8f6f4`, f16-acc | **249 TFLOPS, all four forms identical** | not published | ~256 for `mxf8f6f4` ([t/373618](https://forums.developer.nvidia.com/t/373618)); 213.7 ([t/351993](https://forums.developer.nvidia.com/t/351993)) | no "half-rate plain FP8" on sm_121a |
| INT8 `mma.sync` m16n8k32 | **249 TFLOPS** | not published | 215 ([t/351993](https://forums.developer.nvidia.com/t/351993)) | |
| BF16 / FP16 `mma.sync` m16n8k16 (f32 or f16 acc) | **124 TFLOPS** | not published | **213** ([t/351993](https://forums.developer.nvidia.com/t/351993)) | independently reproduced by a third GB10 owner; still disagrees with mmapeak; see [tensor-cores](docs/tensor-cores.md) |
| TF32 `mma.sync` m16n8k8 | **62 TFLOPS** | not published | 53.3 ([t/351993](https://forums.developer.nvidia.com/t/351993)) | |
| GPU DRAM bandwidth, read-only stream | **234-243 GB/s** (86-89%) | 273 GB/s | ~235 ([t/386823](https://forums.developer.nvidia.com/t/386823)) | 64 MiB-16 GiB footprints |
| GPU DRAM bandwidth, triad | **213-219 GB/s** | 273 GB/s | 200-213 (nvfp4bench `--bandwidth`, [t/373618](https://forums.developer.nvidia.com/t/373618)) | access pattern explains most of the "205 vs 235" gap |
| `cudaMemcpy` H2D/D2H vs kernel reading pinned host memory | **59 GB/s vs 208-225 GB/s** | n/a | n/a | same physical DRAM; SM-copy is 3.5-3.8x faster |
| GPU DRAM latency (pointer chase, `cudaMalloc`) | **386-475 ns**; L2 hit 110-141 ns | L2 = 24 MiB (confirmed) | n/a | pageable `malloc` via ATS: 1.1-1.3 µs |
| RoCE one-way latency, 2 B (`ib_write_lat`) | **1.44 µs** | n/a | n/a | +0.3 µs if pinned to an A725 core |
| RoCE bandwidth per port (`ib_write_bw`) | **111.9 Gb/s** per rail | 200 Gb/s link rate | n/a | PCIe Gen5 x4 per function; rails not tested together |
| NCCL all-reduce, 2 nodes, bf16 | **16.0 µs @ 4 KiB, 20.0 µs @ 16 KiB** | n/a | 75-90 µs @ 10 KiB on a **4-node ring** ([t/385049](https://forums.developer.nvidia.com/t/385049)) | different topology, not comparable |
| Kernel launch, chain of 1,000 | **~2.0 µs eager, 0.70-0.73 µs graph** | n/a | n/a | PDL adds ≤0.25 µs on top |
| NVMe 4 KiB read after ≥3 s idle, APST **on** | **max 19.3-19.8 ms** | PS4 exit latency 45 ms | n/a | factory state |
| ... same with APST **off** | **max ≤1.1 ms** (p50 0.2-0.7 ms) | n/a | n/a | fix in [`fixes/`](fixes/) |
| 10-min FP8 tensor soak, both nodes at once | **no clock-event reasons; ~2.5 GHz; GPU 71 °C; −1 to −2% TFLOPS** | n/a | long large GEMMs throttle ([t/373618](https://forums.developer.nvidia.com/t/373618)) | synthetic register-only load, ~60 W |
| CPU STREAM, 20 cores | **120-124 GB/s** | n/a | n/a | about 45% of nominal DRAM bandwidth |

Run `python3 -I tools/summarise.py` to recompute every "measured" number above from `data/`.

## Findings in brief

1. **No FP8 penalty for the plain instruction on GB10.** The plain `e4m3` `mma.sync`, `kind::f8f6f4`, unit-scale `kind::mxf8f6f4.block_scale` and FP8 with f16 accumulate all run at 248-251 TFLOPS, with the same ~11.8 ns latency. The tested forms compile to different SASS (`QMMA` vs `QMMA.SF`). The real 2x steps are BF16 → FP8 and FP8 → packed FP4. FP4 issued through `mxf8f6f4` (one value per byte) only gets the FP8 rate. → [docs/tensor-cores.md](docs/tensor-cores.md)
2. **Read bandwidth is ~235-243 GB/s; triad and write are lower.** The often-quoted ~205 GB/s is a triad figure. Our triad, 213-219, is in the same range. For weight-streaming decode, the read figure is the relevant ceiling. → [docs/memory.md](docs/memory.md)
3. **Uploads through `cudaMemcpy` are copy-engine-bound at ~59 GB/s.** A kernel reading pinned host memory reaches 208-225 GB/s. GPU random access to pageable `malloc` memory is ~3x slower than to `cudaMalloc` memory. → [docs/memory.md](docs/memory.md)
4. **RoCE between two directly cabled Sparks:** about 1.44 µs one way for small messages and ~112 Gb/s per port. Pinning to an X925 core brings no benefit; pinning to an A725 core costs ~0.3 µs. A 2-node NCCL all-reduce takes 14-20 µs for messages up to 16 KiB. Its 1 MiB all-reduce is anomalously slow (666 µs, slower than 4 MiB). → [docs/interconnect.md](docs/interconnect.md)
5. **NVMe APST causes ~20 ms read stalls after idle gaps.** Disabling APST through the kernel's PM QoS knob removes them, with no reboot. A persistent systemd unit and a revert script are in `fixes/`. → [docs/nvme-apst.md](docs/nvme-apst.md)
6. **No throttling in a 10-minute register-only tensor soak at default clocks.** The "SW Power Capping" counter in `nvidia-smi` mainly grows while the GPU is idle, so a large value does not mean power capping under load. → [docs/thermal.md](docs/thermal.md)

## System

Two DGX Spark units (node-a, node-b). Driver **580.196.07**, CUDA **13.0**, kernel **7.0.0-1027-nvidia**, NCCL **2.32.7**, fio **3.36**. Clocks were at default (unlocked). Each GPU had 48 SMs, 24 MiB L2 and 101,376 B of opt-in shared memory per block. Full details and known gaps are in [docs/system.md](docs/system.md).

Driver versions can change results on GB10. One public report shows a ~3.5x end-to-end regression between 580.142 and 580.159.03 ([r0b0tlab](https://github.com/r0b0tlab/deepseek-v4-flash-nvfp4-gb10-benchmark)). Compare like with like.

## Methodology (short version)

- **Isolation:** no other GPU workload, inference server or container was running on either node. One benchmark ran at a time, except the thermal soak, which ran on both nodes at once.
- **Timing:** CUDA events around batches of kernels. Unless stated otherwise, the **best** of several batches is reported (best of 3-7, depending on the test). Best-of timing gives ceilings, not typical values.
- **Tensor cores:** register-resident `mma.sync` with 8 independent accumulator chains per warp, 4-16 warps per SM, and constant operands. The SASS was checked with `cuobjdump`.
- **Bandwidth:** grid-stride `float4` kernels on `cudaMalloc` buffers. Bytes counted: read 1x, write 1x, copy 2x, triad 3x.
- **Latency:** single-thread random-cycle pointer chase.
- **RoCE:** perftest, GID index 3, MTU 4096, 5,000 iterations per size. `t_typical` is reported.
- **NVMe:** fio, read-only on the raw device, `O_DIRECT`, QD1 with think time for the idle-gap test.
- **Thermal:** 1 s `nvidia-smi` and sysfs thermal-zone sampling.

Each page in `docs/` describes its own method in detail.

## Limitations

- **n = 2 units, one session, one driver/kernel version.** We have no data on unit-to-unit spread beyond these two.
- The **tensor-core ladder ran on node-b only**. Node-a only ran the FP8 soak, which matched.
- The tensor-core and soak kernels use **constant operands, no memory traffic**. These are ceilings and low-power cases, not GEMM performance.
- Our **BF16/FP16 figure conflicts** with one published mmapeak run. Another GB10 owner has since run our `bench/` and got a matching result (see [tensor-cores](docs/tensor-cores.md)); why mmapeak's row is higher is still unknown.
- The **two RoCE rails were not tested together**, and the NCCL environment was not recorded.
- The NVMe idle-gap tests use **small samples** (8-20 IOs per gap). During one APST-off run, a background `find /` was running on node-b for part of the first minute.
- The **idle-power cost of turning APST off was not measured**.
- The GPU clock was not locked, and was only sparsely sampled during the tensor ladder.

## Reproduce

Requirements: CUDA 13.0+ (`nvcc` that supports `sm_121a`), NCCL, gcc with OpenMP, fio, nvme-cli and perftest. Python 3 is used for the summaries (standard library only).

```sh
cd bench
./build.sh                                   # builds bin/*; dumps SASS opcode counts
OUT=results/$(hostname -s) ./run_local.sh    # membw, latency, launch, mma ladder, CPU STREAM (~5 min, needs an idle GPU)
OUT=results/$(hostname -s) ./soak.sh 600     # 10-min tensor soak with telemetry
./nvme_lat.sh apst-on results/nvme           # read-only fio; repeat as apst-off after fixes/apply-apst-off.sh
SERVER=user@node-a CLIENT=user@node-b SERVER_OOB=<node-a mgmt address> ./roce.sh
# NCCL: copy bin/ncclar to both nodes, then:
#   node A: ./bin/ncclar 0 /shared/ncclid      node B: ./bin/ncclar 1 /shared/ncclid
cd .. && python3 -I tools/summarise.py       # or point it at your own results directory
```

`bench/README.md` lists each benchmark's options. If you post your numbers, please include driver version, kernel and clocks.

## Layout

```
README.md            this file
docs/                one page per area (system, tensor-cores, memory, launch, interconnect, nvme-apst, thermal)
bench/               benchmark sources and run scripts
data/node-a, node-b  raw results (JSONL/CSV/text, fio JSON, perftest output)
fixes/               NVMe APST systemd unit, apply and revert scripts, how-to
tools/summarise.py   recomputes the headline numbers from data/
```

## Licence, citation, acknowledgements

MIT, see [LICENSE](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff). Prior work we relied on or compared with is listed in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).
