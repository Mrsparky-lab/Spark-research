#!/bin/bash
# p15: ik_llama.cpp trellis (IQ*_KT) builds of Qwen4 experts from the Q8_0 GGUF + our imatrix.
# usage: kt_quant.sh NAME CUSTOMQ   (non-expert weights Q6_K as in Part 11c; table shard replaced by the shared IQ4_NL table)
NAME=$1; CQ=$2; O=~/p15/models/$NAME; mkdir -p $O
S=~/p15/models/q8/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
echo "$(date +%T) $NAME quant start ($CQ)" >> ~/p15/eval.log
nice -n 10 ~/p15/src/ik_llama.cpp/build/bin/llama-quantize --allow-requantize --keep-split --cuda-quantize --imatrix ~/p15/imatrix-q8.dat \
  --custom-q "$CQ" --per-layer-token-embedding-type q4_0 $S $O/Qwen4-$NAME.gguf Q6_K 16 > $O/quant.log 2>&1
rc=$?
f2=$(ls $O/*-00002-of-00002.gguf 2>/dev/null)
[ -n "$f2" ] && rm -f $f2 && ln -s ~/p11c/models/ref-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf $f2
echo "$(date +%T) $NAME quant done rc=$rc $(du -shL $O/*00001-of-00002.gguf | cut -f1)" >> ~/p15/eval.log
