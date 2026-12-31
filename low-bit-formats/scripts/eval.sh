#!/bin/bash
# Part 15 (copy of Part 11c): evaluate one build on ONE Spark. usage: eval.sh NAME FIRST_SHARD [steps]
# steps: any of ppl,kld,code,bench,mem,he (default all). Table is read lazily from SSD (-lm mmap -lzm on).
NAME=$1; M=$2; STEPS=${3:-ppl,kld,code,bench,mem,he}
B=${B:-$HOME/p11/src/llama.cpp/build/bin}
R=~/p15/results/$NAME; mkdir -p $R
D=~/p11/data
COMMON=${COMMON:-"-ngl 99 -lm mmap -lzm on -fa on"}; SRVX=${SRVX:--lv 4 --cache-ram 0}
log(){ echo "$(date +%T) $NAME $*" | tee -a ~/p15/eval.log; }
dropc(){ sync; sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"; }
nvme(){ awk "\$3==\"nvme0n1\"{print \$6*512}" /proc/diskstats; }
trap "pkill -f \"llama-server.*p15port\" 2>/dev/null; kill \$SAMP 2>/dev/null" EXIT
if [[ $STEPS == *ppl* ]]; then
  log ppl start
  $B/llama-perplexity -m $M $EXTRA -f $D/wt2-test.txt -c 2048 --chunks 40 -b 2048 $COMMON > $R/ppl.log 2>&1
  log "ppl $(grep -o "Final estimate: PPL = [0-9.]* +/- [0-9.]*" $R/ppl.log)"
fi
if [[ $STEPS == *kld* ]]; then
  if [ "$NAME" = "$KLD_BASE_NAME" ]; then
    log kld-base start
    $B/llama-perplexity -m $M $EXTRA -f $D/wt2-test.txt -c 1024 --chunks 24 $COMMON --kl-divergence-base ~/p11c/results/kld-base.bin > $R/kld.log 2>&1
  else
    log kld start
    $B/llama-perplexity -m $M $EXTRA --kl-divergence-base ~/p11c/results/kld-base.bin --kl-divergence -c 1024 --chunks 24 $COMMON > $R/kld.log 2>&1
    log "kld $(grep -E "Mean +KLD" $R/kld.log | head -1) | $(grep -E "Same top" $R/kld.log | head -1)"
  fi
fi
if [[ $STEPS == *code* ]]; then
  if [ "$NAME" = "$KLD_BASE_NAME" ]; then
    $B/llama-perplexity -m $M $EXTRA -f $D/code-test.txt -c 1024 --chunks 40 $COMMON --kl-divergence-base ~/p11c/results/kld-code-base.bin > $R/code.log 2>&1
    log "code-base done"
  else
    $B/llama-perplexity -m $M $EXTRA --kl-divergence-base ~/p11c/results/kld-code-base.bin --kl-divergence -c 1024 --chunks 40 $COMMON > $R/code.log 2>&1
    log "code $(grep -E "Mean +KLD" $R/code.log | head -1)"
  fi
fi
if [[ $STEPS == *bench* ]]; then
  log bench start
  $B/llama-bench -m $M $EXTRA -p 512 -n 128 -r 3 $COMMON -o json > $R/bench.json 2> $R/bench.err
  log "bench $(python3 -c "import json;d=json.load(open(\"$R/bench.json\"));print([(x[\"n_prompt\"],x[\"n_gen\"],round(x[\"avg_ts\"],1)) for x in d])")"
fi
if [[ $STEPS == *mem* || $STEPS == *he* ]]; then
  dropc; sleep 3
  echo "$(awk "/MemAvailable/{print \$2}" /proc/meminfo)" > $R/mem_base_kb
  log server start
  $B/llama-server -m $M $COMMON $EXTRA -c 8192 -np 1 $SRVX --host 127.0.0.1 --port 18411 --alias p15port --jinja > $R/server.log 2>&1 &
  SPID=$!
  ( while kill -0 $SPID 2>/dev/null; do
      echo "$(date +%s.%N | cut -c1-14) $(awk "/^(VmRSS|RssAnon|RssFile|RssShmem|VmHWM):/{printf \"%s \", \$2}" /proc/$SPID/status) $(awk "/read_bytes/{print \$2}" /proc/$SPID/io) $(awk "/MemAvailable/{print \$2}" /proc/meminfo) $(nvme) $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F", " -v p=$SPID "\$1==p{print \$2}")"
      sleep 0.5; done ) > $R/mem.log &
  SAMP=$!
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:18411/health >/dev/null && break; sleep 2; done
  sleep 3
  echo "$(awk "/MemAvailable/{print \$2}" /proc/meminfo)" > $R/mem_loaded_kb
  if [[ $STEPS == *mem* ]]; then
    log mem/ssd test
    python3 -I ~/p15/scripts/ssd_probe.py --base http://127.0.0.1:18411 --pid $SPID --out $R/ssd.json > $R/ssd.log 2>&1
    log "ssd $(tail -1 $R/ssd.log)"
  fi
  if ! curl -sf http://127.0.0.1:18411/health >/dev/null; then log "server not healthy, skipping mem/he"; STEPS=${STEPS//he/}; fi
  if [[ $STEPS == *he* ]]; then
    log he start
    python3 -I ~/p11/humaneval_run.py --base http://127.0.0.1:18411/v1 --model p15port --out $R/he > $R/he.log 2>&1
    log "he $(tail -1 $R/he.log)"
  fi
  kill $SPID; sleep 5; kill $SAMP 2>/dev/null
  python3 -I ~/p15/scripts/memsum.py $R > $R/mem_summary.json; log "mem $(cat $R/mem_summary.json)"
fi
log done
