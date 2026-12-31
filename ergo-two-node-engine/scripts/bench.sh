#!/bin/bash
# p13c: llama-bench on the 2-Spark setup. Extra args are passed through. Output -> ~/p13c/logs/bench-<tag>.log
tag=$1; shift
cd ~/p13c; B=${P13C_BIN:-bin}
LD_LIBRARY_PATH=$B $B/llama-bench -m model/Ergo-1.6bpw-IQ1_S-00001-of-00007.gguf --rpc ${PEER_IP:-10.0.0.2}:50052 -ngl 99 -fa 1 -p 512 -n 128 -r 2 "$@" > logs/bench-$tag.log 2> logs/bench-$tag.err
tail -4 logs/bench-$tag.log
