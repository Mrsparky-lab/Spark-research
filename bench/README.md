# Benchmarks

Build everything with `./build.sh` (CUDA 13.0+, `-gencode arch=compute_121a,code=sm_121a`).

| Binary / script | What it measures | Usage |
|---|---|---|
| `membw` | GPU read/write/copy/triad/D2D bandwidth at 4 MiB-16 GiB; H2D/D2H; kernel reading pinned host and pageable (ATS) memory | `./bin/membw` (needs ~48 GiB free for the 16 GiB step) |
| `latency` | single-thread pointer chase: `cudaMalloc`, `malloc` via ATS, `cudaMallocManaged` | `./bin/latency` |
| `launch` | per-kernel cost for chains of 100/1,000 kernels: eager, graph, PDL | `./bin/launch` |
| `mmaladder` | tensor-core throughput for 12 `mma.sync` kinds at 4/8/16 warps per SM | `./bin/mmaladder [iters]` |
| | latency mode (1 warp) | `./bin/mmaladder 20000 lat` |
| | soak mode (FP8 `mxf8f6f4`, unit scales) | `./bin/mmaladder 400000 soak <seconds>` |
| `cpustream` | OpenMP STREAM copy/scale/add/triad; with a 2nd argument, single-thread pointer chase | `OMP_PLACES=... ./bin/cpustream [n] [lat]` |
| `ncclar` | 2-rank NCCL all-reduce/all-gather, eager and graph, without MPI | `./bin/ncclar <rank> <shared id file>` (rank 0 first) |
| `run_local.sh` | all single-node GPU/CPU tests in sequence | `OUT=dir ./run_local.sh` |
| `soak.sh` | tensor soak + 1 s telemetry | `OUT=dir ./soak.sh 600` |
| `nvme_lat.sh` | read-only NVMe idle-gap and steady-state latency (fio) | `./nvme_lat.sh <label> <outdir> [/dev/nvme0n1]` |
| `roce.sh` | perftest latency/bandwidth between two nodes | see header |
| `dmon.sh` | background `nvidia-smi` clock/power logger | `./dmon.sh start file` / `./dmon.sh stop` |

Notes:
- Run on an idle GPU. These tests allocate up to ~48 GiB and saturate the GPU.
- `nvme_lat.sh` only reads (`fio --readonly`), but it does read the raw block device, so it needs root.
- The core numbers in `run_local.sh` and `roce.sh` (X925 = 5-9 and 15-19, A725 = 0-4 and 10-14) match our units. Check yours with `lscpu -e`.
- `run_local.sh`, `soak.sh`, `nvme_lat.sh` and `roce.sh` are cleaned-up versions of the scripts we ran. The only changes are paths, host names and output naming. The C/CUDA sources are the ones that produced `data/`, apart from one comment.
