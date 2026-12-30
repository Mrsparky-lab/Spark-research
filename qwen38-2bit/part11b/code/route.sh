#!/bin/bash
# routing pass (ids only kept) with the ISTA 2-bit model, using Part 11 hooked build read-only
B=~/p11/src/llama.cpp/build/bin
M=~/p11/models/ista-Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
for k in code chat; do
  D=~/p11b/route/$k; mkdir -p $D; rm -f $D/L*
  echo "$(date +%T) route $k start" >> ~/p11b/run.log
  P11_DUMP_DIR=$D P11_DOWN_MAX=0 $B/llama-imatrix -m $M -f ~/p11b/data/$k.txt -c 512 --chunks 128 -b 512 -ub 512 -ngl 99 -lm mmap -lzm on -fa on -o $D/imatrix.gguf > $D/imatrix.log 2>&1
  echo "$(date +%T) route $k done rc=$?" >> ~/p11b/run.log
  rm -f $D/L*.x
done
