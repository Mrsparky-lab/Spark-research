#!/bin/bash
# control: same mix as A but experts chosen at random (not by usage)
cd ~/p11b; P=~/.venvs/moe-study/bin/python
M=~/p11b/links/ista/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
until grep -q "queue done" eval.log; do sleep 30; done
echo "$(date +%T) gptq-random start" >> run.log
$P -I scripts/gptq_mix.py --src ~/p11b/links/q8/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf --dumps ~/p11b/links/dump --plan plan_random.json --out ~/p11b/mix_random --gguf-py ~/p11b/src/llama.cpp/gguf-py > gptq_random.log 2>&1
echo "$(date +%T) gptq-random done rc=$?" >> run.log
echo '{"name":"A-random","q1_frac":0.25,"q3_frac":0.18,"order":"'$HOME'/p11b/usage/order_random.npy","mix":"mix_random"}' > shards/A-random.json
echo "$(date +%T) A-random shard build" >> eval.log
$P -I scripts/build_shard.py shards/A-random.json shards/A-random.gguf >> eval.log 2>&1 || exit 1
bash scripts/eval_one.sh A-random $M shards/A-random.gguf ppl,kld,code,he
cp shards/A-random.gguf.json results/A-random/shard.json; touch results/A-random/done; rm -f shards/A-random.gguf
echo "$(date +%T) queue3 done" >> eval.log
