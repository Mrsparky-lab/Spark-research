#!/bin/bash
# Part 11b eval (same settings as Part 11 eval_one.sh). usage: eval_one.sh NAME BASE_SHARD1 SHARD|none [steps]
NAME=$1; M=$2; SH=$3; STEPS=${4:-ppl,kld,code,bench,he}
B=~/p11b/src/llama.cpp/build/bin; R=~/p11b/results/$NAME; mkdir -p $R; D=~/p11b/evaldata
COMMON="-ngl 99 -lm mmap -lzm on -fa on"
X=""; [ "$SH" != none ] && X="--shard $SH" && export P11B_SHARD=$SH
log(){ echo "$(date +%T) $NAME $*" | tee -a ~/p11b/eval.log; }
( while true; do echo "$(date +%s) $(awk "/MemAvailable/{print \$2}" /proc/meminfo) $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits | tr -d " ")"; sleep 2; done ) > $R/mem.log &
SAMP=$!
trap "kill $SAMP 2>/dev/null; pkill -f \"llama-server.*p11bport\" 2>/dev/null" EXIT
if [[ $STEPS == *ppl* ]]; then
  log ppl start
  $B/llama-perplexity -m $M $X -f $D/wt2-test.txt -c 2048 --chunks 40 -b 2048 $COMMON > $R/ppl.log 2>&1
  log "ppl $(grep -o "Final estimate: PPL = [0-9.]* +/- [0-9.]*" $R/ppl.log)"
fi
if [[ $STEPS == *kld* ]]; then
  log kld start
  $B/llama-perplexity -m $M $X --kl-divergence-base $D/kld-base.bin --kl-divergence -c 1024 --chunks 24 $COMMON > $R/kld.log 2>&1
  log "kld $(grep -E "Mean +KLD" $R/kld.log | head -1) | $(grep -E "Same top p" $R/kld.log | tail -1)"
fi
if [[ $STEPS == *code* ]]; then
  $B/llama-perplexity -m $M $X -f $D/code-test.txt $COMMON -c 1024 --chunks 40 --kl-divergence-base $D/kld-code-base.bin --kl-divergence > $R/code.log 2>&1
  log "code $(grep -E "Mean +KLD" $R/code.log | head -1)"
fi
if [[ $STEPS == *bench* ]]; then
  log bench start
  $B/llama-bench -m $M -p 512 -n 128 -r 3 $COMMON -o json > $R/bench.json 2> $R/bench.err
  log "bench $(python3 -c "import json;d=json.load(open(\"$R/bench.json\"));print([(x[\"n_prompt\"],x[\"n_gen\"],round(x[\"avg_ts\"],1)) for x in d])")"
fi
if [[ $STEPS == *he* ]]; then
  $B/llama-server -m $M $X $COMMON -c 8192 -np 1 --host 127.0.0.1 --port 18312 --alias p11bport --jinja > $R/server.log 2>&1 &
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:18312/health >/dev/null && break; sleep 5; done
  sleep 5
  echo "$(awk "/MemAvailable/{print \$2}" /proc/meminfo) $(ps -o rss= -p $(pgrep -f "llama-server.*p11bport" | head -1))" > $R/mem_loaded_kb
  log he start
  python3 -I ~/p11b/scripts/humaneval_run.py --base http://127.0.0.1:18312/v1 --model p11bport --out $R/he --data $D/humaneval.jsonl > $R/he.log 2>&1
  log "he $(tail -1 $R/he.log)"
  pkill -f "llama-server.*p11bport"; sleep 5
fi
log done
