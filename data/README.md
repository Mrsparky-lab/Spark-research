# Raw data

`node-a` and `node-b` are the two DGX Spark units. For RoCE and NCCL, node-a was the server/rank 1 and node-b the client/rank 0. All files were written by the scripts in `bench/` on 27 Dec 2026. Times in CSV files are UTC.

Changes made for publication:
- hostnames replaced with `NODE`; files renamed;
- RoCE link addresses replaced with `10.0.1.x` (rail 1) and `10.0.2.x` (rail 2);
- QPN/PSN/RKey/virtual addresses removed from perftest headers;
- root filesystem UUID removed from the kernel command line;
- the raw 256-byte APST table dump replaced with a decoded text version (`apst-table-before.txt`).
No measured values were changed.

| File | Content | Source |
|---|---|---|
| `node-*/membw.jsonl` | device properties (line 1), GPU bandwidth per footprint, H2D/D2H, SM-copy from host | `bench/membw.cu` |
| `node-*/gpu-latency.jsonl` | pointer-chase latency per footprint, stride and allocation type | `bench/latency.cu` |
| `node-*/launch.jsonl` | per-kernel launch cost: eager / graph / PDL | `bench/launch.cu` |
| `node-*/cpu-stream.jsonl` | CPU STREAM per core set + single-thread chase (X925 core 9, then A725 core 2) | `bench/cpustream.c` |
| `node-b/mma-throughput.jsonl` | tensor-core ladder: 48/96/192 blocks x 4 warps | `bench/mmaladder.cu` |
| `node-b/mma-latency.jsonl` | 1 warp, 8 chains, per kind | `bench/mmaladder.cu ... lat` |
| `node-b/mmaladder.sass` | `cuobjdump -sass` of the ladder binary | |
| `node-b/clk-mma.csv`, `dmon-mma.txt`, `node-*/clk-gpu-2032.csv` | sparse clock/power samples during single-node runs | `bench/dmon.sh` |
| `node-b/roce/*.txt` | perftest output (client side) | `bench/roce.sh` |
| `node-b/nccl-rank0.jsonl` | NCCL all-reduce / all-gather, 2 ranks | `bench/ncclar.cu` |
| `node-*/nvme/apst-{on,off}-*.json` | fio JSON, idle-gap / 30 s idle / steady state | `bench/nvme_lat.sh` |
| `node-*/nvme-summary-apst-{on,off}.txt` | printed summary of the above | `bench/nvme_lat.sh` |
| `node-*/apst-before.txt`, `apst-after.txt`, `apst-table-before.txt` | APST feature, power-state table and kernel settings before/after the fix | `nvme get-feature`, `nvme id-ctrl` |
| `node-*/soak-tflops.jsonl` | TFLOPS per kernel launch during the 600 s soak (`t` = seconds since start) | `bench/soak.sh` |
| `node-*/soak-smi.csv` | timestamp, SM clock, power, GPU temp, active reasons bitmask, SW power cap, SW thermal, HW slowdown, utilisation | `bench/soak.sh` |
| `node-*/soak-thermal.txt` | unix time, hottest thermal zone (m°C), mean CPU `scaling_cur_freq` (kHz) | `bench/soak.sh` |
| `node-*/soak-perf-{before,after}.txt` | `nvidia-smi -q -d PERFORMANCE` (driver, CUDA, reason counters) | `bench/soak.sh` |
| `node-b/combo-*` | 3-min GPU FP8 soak run alongside an all-core CPU STREAM (GPU side only) | manual |
