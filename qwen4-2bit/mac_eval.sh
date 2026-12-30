#!/bin/bash
# Part 11c on the Mac: llama.cpp Metal, our 2-bit Qwen4 core + n-gram table read lazily from SSD.
# usage: mac_eval.sh NAME FIRST_SHARD
NAME=$1; M=$2
B=~/mrsparky/p11c/src/llama.cpp/build/bin; R=~/mrsparky/p11c/results/$NAME; mkdir -p $R
COMMON="-ngl 99 -lm mmap -lzm on -fa on"
log(){ echo "$(date +%T) $NAME $*" | tee -a ~/mrsparky/p11c/eval.log; }
while pgrep -f "p3f/train.py" >/dev/null; do sleep 30; done   # one GPU job at a time
log bench start
nice -n 5 $B/llama-bench -m $M -p 512 -n 128 -r 3 $COMMON -o json > $R/bench.json 2> $R/bench.err
log "bench $(python3 -c "import json;d=json.load(open('$R/bench.json'));print([(x['n_prompt'],x['n_gen'],round(x['avg_ts'],1)) for x in d])")"
log server start
nice -n 5 $B/llama-server -m $M $COMMON -c 8192 -np 1 -lv 4 --cache-ram 0 --host 127.0.0.1 --port 18412 --alias p11cmac --jinja > $R/server.log 2>&1 &
SPID=$!
( while kill -0 $SPID 2>/dev/null; do echo "$(date +%s) $(ps -o rss= -p $SPID)"; sleep 1; done ) > $R/rss.log &
for i in $(seq 1 180); do curl -sf http://127.0.0.1:18412/health >/dev/null && break; sleep 2; done
log he start
~/mrsparky/.venv/bin/python -I ~/mrsparky/p11c/humaneval_mac.py --base http://127.0.0.1:18412/v1 --model p11cmac --out $R/he > $R/he.log 2>&1
log "he $(tail -1 $R/he.log)"
footprint -p $SPID > $R/footprint.txt 2>&1
vmmap --summary $SPID > $R/vmmap.txt 2>&1
kill $SPID; sleep 3
log "rss peak MiB $(awk '{if($2>m)m=$2}END{print int(m/1024)}' $R/rss.log); footprint $(grep -iE 'phys_footprint|Footprint:' $R/footprint.txt | head -2 | tr -s ' ' | tr '\n' ' ')"
log done
