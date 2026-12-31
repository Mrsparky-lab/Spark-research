#!/bin/bash
# p15: evaluate each new build as soon as its quantisation finishes (Part 11c tests via eval.sh).
cd ~/p15
waitq(){ until grep -q "$1 quant done" eval.log; do sleep 20; done; grep -q "$1 quant done rc=0" eval.log; }
for n in kt-mix kt-2125 kt-175; do  # ik: MMQ is broken on GB10 (ik issue 2484), so cuBLAS build + mmq-id-size=0
  waitq $n || { echo "$(date +%T) $n skipped (quant failed)" >> eval.log; continue; }
  B=$HOME/p15/src/ik_llama.cpp/build-cublas/bin COMMON="-ngl 99 -fa on -cuda mmq-id-size=0" SRVX="--cache-ram 0" \
    flock gpu.lock nice -n 10 bash scripts/eval.sh ik-$n $HOME/p15/models/$n/Qwen4-$n-00001-of-00002.gguf
done
for n in ml-iq1_m ml-iq1_s; do
  waitq $n || { echo "$(date +%T) $n skipped (quant failed)" >> eval.log; continue; }
  flock gpu.lock nice -n 10 bash scripts/eval.sh $n $HOME/p15/models/$n/Qwen4-$n-00001-of-00002.gguf
done
