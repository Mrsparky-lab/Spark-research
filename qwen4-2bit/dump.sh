#!/bin/bash
# activation dump on the 4-bit reference (UD-Q4_K_XL): MoE inputs + routing ids per layer, for GPTQ
B=~/p11/src/llama.cpp/build/bin
M=~/p11c/dl/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
mkdir -p ~/p11c/dump && rm -f ~/p11c/dump/L*
echo "$(date +%T) dump start" >> ~/p11c/eval.log
P11_DUMP_DIR=$HOME/p11c/dump P11_DOWN_MAX=0 $B/llama-imatrix -m $M -f ~/p11/data/calib.txt -c 512 --chunks 256 -b 512 -ub 512 \
  -ngl 99 -lm mmap -lzm on -fa on -o ~/p11c/dump/imatrix-ref.gguf > ~/p11c/dump/imatrix.log 2>&1
echo "$(date +%T) dump done rc=$? $(du -sh ~/p11c/dump | cut -f1)" >> ~/p11c/eval.log
