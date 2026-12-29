#!/bin/bash
# Build all microbenchmarks for GB10 (sm_121a).
# Needs CUDA 13.0+ nvcc. Use the explicit -gencode form: with plain -arch=sm_121a, nvcc 13.0 also embeds
# compute_121 PTX, which rejects the block-scaled kind:: mma instructions.
set -euo pipefail
cd "$(dirname "$0")"
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
ARCH="-gencode arch=compute_121a,code=sm_121a"
mkdir -p bin
$NVCC -O3 $ARCH -o bin/membw     membw.cu
$NVCC -O3 $ARCH -o bin/latency   latency.cu
$NVCC -O3 $ARCH -o bin/launch    launch.cu
$NVCC -O3 $ARCH -o bin/mmaladder mmaladder.cu
$NVCC -O3 $ARCH -o bin/ncclar    ncclar.cu -lnccl
gcc -O3 -march=native -fopenmp -o bin/cpustream cpustream.c
# Optional: confirm that each mma kind compiled to a distinct SASS opcode
if command -v cuobjdump >/dev/null; then cuobjdump -sass bin/mmaladder > bin/mmaladder.sass; \
  grep -oE '(QMMA|OMMA|HMMA|IMMA)[A-Z0-9.]*' bin/mmaladder.sass | sort | uniq -c; fi
