#!/bin/bash
# p9b window: measure one booted config. usage: measure.sh TAG [REF_TAG]
#  1. exactness: 8 fixed prompts, single stream, greedy, 256 tokens; compared with out/ref-REF_TAG.jsonl (default L)
#  2. timing (only if exact, or for live tags L*): 3 repeats x (code set, chat set), single stream, 512 tokens
#  engine 'done' lines (decode tok/s, rounds, tokens) are collected from the rank-0 container log afterwards.
set -uo pipefail
TAG=$1; REF=${2:-L}
W=$HOME/p9b/win; O=$W/out; L=$O/measure-$TAG.log
log() { echo "[$(date +%T)] $*" | tee -a $L; }
eng() { docker ps --format "{{.Names}} {{.Image}}" | grep " engine-engine:" | grep -v vision | head -1 | cut -d" " -f1; }
clk() { echo "$(date +%T) head $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader | tr -d ' ') worker $(ssh worker nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader | tr -d ' ') zoneW $(ssh worker 'cat /sys/class/thermal/thermal_zone*/temp' | sort -n | tail -1)" >> $O/clocks-$TAG.log; }
LD="python3 -I $W/load.py"
E=$(eng); log "engine container $E"
( while true; do clk; sleep 3; done ) & CLKPID=$!
trap "kill $CLKPID 2>/dev/null" EXIT
T0=$(date +%s)
rm -f $O/ref-$TAG.jsonl
$LD --in $W/prompts/ref8.jsonl --out $O/ref-$TAG.jsonl --max-tokens 256 >> $L 2>&1
if [ "$TAG" != "$REF" ]; then
  python3 -I $W/cmp.py $O/ref-$REF.jsonl $O/ref-$TAG.jsonl | tee -a $L
  exact=$(python3 -I $W/cmp.py $O/ref-$REF.jsonl $O/ref-$TAG.jsonl | grep -c '"identical": 8')
else exact=1; fi
if [ "$exact" != 1 ] && [[ "$TAG" != L* ]]; then log "NOT EXACT: no timing for $TAG"; echo "{\"tag\":\"$TAG\",\"exact\":false}" > $O/sum-$TAG.json; exit 2; fi
for rep in 1 2 3; do
  for dom in code chat; do
    [ -e $HOME/p9b/STOP_WINDOW ] && { log STOP_WINDOW; exit 3; }
    rm -f $O/t-$TAG-$rep-$dom.jsonl
    log "rep $rep $dom"
    $LD --in $W/prompts/$dom.jsonl --out $O/t-$TAG-$rep-$dom.jsonl --max-tokens 512 >> $L 2>&1
  done
done
docker logs $E 2>&1 | grep "engine\] done chatcmpl" | tail -44 > $O/done-$TAG.log; log "done lines: $(wc -l < $O/done-$TAG.log)"
python3 -I $W/summ.py $TAG > $O/sum-$TAG.json; cat $O/sum-$TAG.json | tee -a $L
log "MEASURED $TAG"
