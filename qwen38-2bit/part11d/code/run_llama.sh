#!/bin/bash
# run_llama.sh NAME BIN MODEL [he] -- extra server args
NAME=$1; BIN=$2; M=$3; HE=$4; shift 4; [ "$1" = "--" ] && shift
R=~/p11d/res/$NAME; mkdir -p $R
log(){ echo "$(date +%T) $NAME $*" | tee -a ~/p11d/eval.log; }
echo "$(awk "/MemAvailable/{print \$2}" /proc/meminfo)" > $R/mem_before_kb
~/p11d/scripts/memsamp.sh $R/mem.log & SAMP=$!
trap "kill $SAMP 2>/dev/null; pkill -f \"llama-server.*p11dport\" 2>/dev/null" EXIT
$BIN/llama-server -m $M -ngl 99 -lm mmap -lzm on -fa on -c 16384 -np 1 --host 127.0.0.1 --port 18411 --alias p11dport --jinja "$@" > $R/server.log 2>&1 &
for i in $(seq 1 240); do curl -sf http://127.0.0.1:18411/health >/dev/null && break; pgrep -f "llama-server.*p11dport" >/dev/null || break; sleep 5; done
curl -sf http://127.0.0.1:18411/health >/dev/null || { log "server failed"; exit 1; }
log "server up, args: $*"
python3 -I ~/p11d/scripts/speed.py --base http://127.0.0.1:18411/v1 --model p11dport --out $R > $R/speed.log 2>&1
log "speed $(tail -1 $R/speed.log)"
if [ "$HE" = he ]; then
  log he start
  python3 -I ~/p11d/scripts/humaneval_run.py --base http://127.0.0.1:18411/v1 --model p11dport --out $R/he --data ~/p11b/evaldata/humaneval.jsonl > $R/he.log 2>&1
  log "he $(tail -1 $R/he.log)"
fi
grep -i "draft acceptance\|accept" $R/server.log | tail -3 > $R/accept.txt
log done
