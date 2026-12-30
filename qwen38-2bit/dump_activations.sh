#!/bin/bash
# activation dump on the 4-bit reference: MoE inputs + routing per layer for GPTQ
B=~/p11/src/llama.cpp/build/bin
M=$(ls ~/p11/models/unsloth-Q4_K_XL/*00001-of-*.gguf)
mkdir -p ~/p11/dump && rm -f ~/p11/dump/L*
echo "$(date +%T) dump start" >> ~/p11/eval.log
P11_DUMP_DIR=$HOME/p11/dump P11_DOWN_MAX=4096 $B/llama-imatrix -m $M -f ~/p11/data/calib.txt -c 512 --chunks 256 -b 512 -ub 512 \
  -ngl 99 -lm mmap -lzm on -fa on -o ~/p11/dump/imatrix-ref.gguf > ~/p11/dump/imatrix.log 2>&1
echo "$(date +%T) dump done rc=$? $(du -sh ~/p11/dump | cut -f1)" >> ~/p11/eval.log
