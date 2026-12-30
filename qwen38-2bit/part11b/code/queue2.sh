#!/bin/bash
# Part 11b eval queue on the worker (one GPU job at a time)
cd ~/p11b; P=~/.venvs/moe-study/bin/python; B=~/p11b/src/llama.cpp/build/bin
M=~/p11b/links/ista/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
COMMON="-ngl 99 -lm mmap -lzm on -fa on"
until grep -q "gptq done" run.log; do sleep 30; done
grep -q "gptq done rc=0" run.log || exit 1
# exactness test: base experts split into 3 random groups in layers 0/20/47 must give identical logits
if [ ! -f results/exact.txt ]; then
  $B/llama-perplexity -m $M -f evaldata/wt2-test.txt -c 2048 --chunks 4 -b 2048 $COMMON > results/exact-base.log 2>&1
  $B/llama-perplexity -m $M --shard shards/test3.gguf -f evaldata/wt2-test.txt -c 2048 --chunks 4 -b 2048 $COMMON > results/exact-groups.log 2>&1
  a=$(grep -o "Final estimate: PPL = [0-9.]*" results/exact-base.log); b=$(grep -o "Final estimate: PPL = [0-9.]*" results/exact-groups.log)
  echo "base: $a | groups: $b | groups loaded: $(grep -c p11b results/exact-groups.log)" > results/exact.txt
  echo "$(date +%T) exact $(cat results/exact.txt)" >> eval.log
  rm -f shards/test3.gguf
fi
for v in $(cat variants.txt); do
  name=${v%%:*}; rest=${v#*:}; q1=${rest%%:*}; q3=${rest#*:}
  [ -f results/$name/done ] && continue
  if [ "$name" = ista-native ]; then
    bash scripts/eval_one.sh $name $M none bench; touch results/$name/done; continue
  fi
  R3=false; [ "$q1" = r ] && R3=true && q1=0 && q3=0
  echo "{\"name\":\"$name\",\"q1_frac\":$q1,\"q3_frac\":$q3,\"rand3\":$R3}" > shards/$name.json
  echo "$(date +%T) $name shard build" >> eval.log
  $P -I scripts/build_shard.py shards/$name.json shards/$name.gguf >> eval.log 2>&1 || { echo "$(date +%T) $name shard FAILED" >> eval.log; continue; }
  if $R3; then bash scripts/eval_one.sh $name $M shards/$name.gguf ppl,kld,code; else bash scripts/eval_one.sh $name $M shards/$name.gguf; fi
  mkdir -p results/$name; cp shards/$name.gguf.json results/$name/shard.json; touch results/$name/done
  [ "$name" != KEEP ] && rm -f shards/$name.gguf
done
echo "$(date +%T) queue done" >> eval.log
