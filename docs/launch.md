# Kernel launch cost: eager vs CUDA graph vs PDL

A chain of N = 100 or 1,000 kernels on one stream. The result is µs per kernel: wall time for the whole chain divided by N, best of 6 timed runs after one warm-up. "PDL" means programmatic dependent launch (`cudaLaunchAttributeProgrammaticStreamSerialization` plus `griddepcontrol.wait` / `launch_dependents` in the kernel). Source: `bench/launch.cu`. Raw data: `data/node-*/launch.jsonl`.

| Kernel (N = 1,000) | eager | eager + PDL | graph | graph + PDL |
|---|---|---|---|---|
| empty, 1 block x 32 threads | 1.89-1.99 | 1.55-1.59 | **0.70** | 0.56 |
| empty, 48 blocks x 256 threads | 1.99-2.04 | 1.55-1.59 | **0.73** | 0.46-0.47 |
| ~4.5 µs ALU kernel, 96 blocks x 256 | 6.15 | 4.58-4.65 | 4.86-4.93 | 4.60 / 4.96 |

Ranges cover both nodes. Where the two nodes differed noticeably, both values are given as node-b / node-a.

- **CUDA graphs cut the per-kernel cost from about 2 µs to about 0.7 µs.** In a graph, PDL saves another 0.15-0.25 µs per kernel boundary for empty kernels.
- For a kernel with a few µs of real work, graph+PDL saved about 0.3 µs per kernel on node-b. On node-a it was 0.1 µs *slower* than graph alone. **At this scale PDL's benefit is small and noisy.**
- A single empty kernel timed on its own with events, from launch to completion, took 2.1-3.2 µs.

Rule of thumb: an engine that issues about 1,000 kernels per decode step pays about 2 ms per step if it launches them eagerly, and about 0.7 ms with graphs.
