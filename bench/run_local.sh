#!/bin/bash
# Run the single-node GPU/CPU microbenchmarks on one GB10 and write JSONL to $OUT.
# Run on an otherwise idle machine (no inference server, no other GPU work).
# Usage: OUT=results/node-x ./run_local.sh
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-results/local}; mkdir -p "$OUT"
nvidia-smi --query-gpu=driver_version,name --format=csv > "$OUT/nvidia-smi.csv"
uname -r > "$OUT/kernel.txt"
./dmon.sh start "$OUT/clk-gpu.csv"
./bin/membw   > "$OUT/membw.jsonl"
./bin/latency > "$OUT/gpu-latency.jsonl"
./bin/launch  > "$OUT/launch.jsonl"
./bin/mmaladder 20000       > "$OUT/mma-throughput.jsonl"
./bin/mmaladder 20000 lat   > "$OUT/mma-latency.jsonl"
./dmon.sh stop
# CPU STREAM: all cores, each core cluster, one core of each type.
# Core numbering below is what lscpu reported on our units: 0-4,10-14 = Cortex-A725, 5-9,15-19 = Cortex-X925.
# Check yours with: lscpu -e=CPU,MAXMHZ
OMP_NUM_THREADS=20 OMP_PROC_BIND=spread ./bin/cpustream >> "$OUT/cpu-stream.jsonl"
OMP_NUM_THREADS=10 OMP_PROC_BIND=close OMP_PLACES="{5},{6},{7},{8},{9},{15},{16},{17},{18},{19}" ./bin/cpustream >> "$OUT/cpu-stream.jsonl"
OMP_NUM_THREADS=10 OMP_PROC_BIND=close OMP_PLACES="{0},{1},{2},{3},{4},{10},{11},{12},{13},{14}" ./bin/cpustream >> "$OUT/cpu-stream.jsonl"
OMP_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES="{9}" ./bin/cpustream 200000000 lat >> "$OUT/cpu-stream.jsonl"
OMP_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES="{2}" ./bin/cpustream 200000000 lat >> "$OUT/cpu-stream.jsonl"
echo "done -> $OUT"
