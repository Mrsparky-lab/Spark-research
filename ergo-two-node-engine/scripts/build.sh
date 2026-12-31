#!/bin/bash
# p13c: build patched llama.cpp (CUDA sm_121 + RPC + RDMA) into ~/p13c/src/llama.cpp/build
set -e
export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
cd ~/p13c/src/llama.cpp
cmake -S . -B build -DGGML_CUDA=ON -DGGML_RPC=ON -DGGML_RPC_RDMA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > ~/p13c/logs/cmake.log 2>&1
cmake --build build -j ${JOBS:-10} --target llama-server llama-bench ggml-rpc-server llama-perplexity llama-batched-bench > ~/p13c/logs/build.log 2>&1
mkdir -p ~/p13c/bin2 && cp -a build/bin/. ~/p13c/bin2/
