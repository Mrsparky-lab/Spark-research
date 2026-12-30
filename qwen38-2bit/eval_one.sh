#!/bin/bash
# Part 11: evaluate one GGUF on ONE Spark. usage: eval_one.sh NAME MODEL_SHARD1 [steps]
# steps: any of ppl,kld,bench,he (default all). Results in ~/p11/results/NAME
NAME=$1; M=$2; STEPS=${3:-ppl,kld,bench,he}
B=~/p11/src/llama.cpp/build/bin
R=~/p11/results/$NAME; mkdir -p $R
D=~/p11/data
COMMON="-ngl 99 -lm mmap -lzm on -fa on"
log(){ echo "$(date +%T) $NAME $*" | tee -a ~/p11/eval.log; }
# memory sampler: min MemAvailable + max used during this eval
( while true; do echo "$(date +%s) $(awk '/MemAvailable/{print $2}' /proc/meminfo) $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits | tr -d ' ')"; sleep 2; done ) > $R/mem.log &
SAMP=$!
trap "kill $SAMP 2>/dev/null; pkill -f 'llama-server.*p11port' 2>/dev/null" EXIT
base_avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo); echo $base_avail > $R/mem_base_kb

if [[ $STEPS == *ppl* ]]; then
  log ppl start
  $B/llama-perplexity -m $M -f $D/wt2-test.txt -c 2048 --chunks 40 -b 2048 $COMMON > $R/ppl.log 2>&1
  log "ppl $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' $R/ppl.log)"
fi
if [[ $STEPS == *kld* ]]; then
  if [ "$NAME" = "$KLD_BASE_NAME" ]; then
    log kld-base start
    $B/llama-perplexity -m $M -f $D/wt2-test.txt -c 1024 --chunks 24 $COMMON --kl-divergence-base ~/p11/results/kld-base.bin > $R/kld.log 2>&1
  else
    log kld start
    $B/llama-perplexity -m $M --kl-divergence-base ~/p11/results/kld-base.bin --kl-divergence -c 1024 --chunks 24 $COMMON > $R/kld.log 2>&1
    log "kld $(grep -E 'Mean +KLD' $R/kld.log | head -1) | $(grep -E 'Same top' $R/kld.log | head -1)"
  fi
fi
if [[ $STEPS == *bench* ]]; then
  log bench start
  $B/llama-bench -m $M -p 512 -n 128 -r 3 $COMMON -o json > $R/bench.json 2> $R/bench.err
  log "bench $(python3 -c "import json;d=json.load(open('$R/bench.json'));print([(x['n_prompt'],x['n_gen'],round(x['avg_ts'],1)) for x in d])")"
fi
if [[ $STEPS == *he* ]]; then
  log server start
  $B/llama-server -m $M $COMMON -c 8192 -np 1 --host 127.0.0.1 --port 18311 --alias p11port --jinja > $R/server.log 2>&1 &
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:18311/health >/dev/null && break; sleep 5; done
  sleep 5
  # resident memory with the server loaded and idle
  echo "$(awk '/MemAvailable/{print $2}' /proc/meminfo) $(ps -o rss= -p $(pgrep -f 'llama-server.*p11port' | head -1))" > $R/mem_loaded_kb
  log he start
  python3 -I ~/p11/humaneval_run.py --base http://127.0.0.1:18311/v1 --model p11port --out $R/he > $R/he.log 2>&1
  log "he $(tail -1 $R/he.log)"
  pkill -f 'llama-server.*p11port'; sleep 5
fi
log done
