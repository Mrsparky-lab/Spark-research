#!/bin/bash
# p15: EXL3 eval with the Part 11c tests. usage: exl3_chain.sh NAME MODEL_DIR
NAME=$1; M=$2; R=~/p15/results/$NAME; mkdir -p $R; P=~/.venvs/p15-exl3/bin/python; S=~/p15/scripts/exl3_eval.py
log(){ echo "$(date +%T) $NAME $*" >> ~/p15/eval.log; }
cd /tmp
bash ~/p15/scripts/exl3_kld.sh $NAME $M
$P -s $S ppl --model $M --text ~/p11/data/wt2-test.txt --chunks 40 > $R/ppl.json 2> $R/ppl.err; log "ppl $(cat $R/ppl.json)"
$P -s $S bench --model $M > $R/bench.json 2> $R/bench.err; log "bench $(cat $R/bench.json)"
sync; sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"; sleep 3
$P -s $S serve --model $M --port 18412 > $R/serve.log 2>&1 & SP=$!
( while kill -0 $SP 2>/dev/null; do echo "$(date +%s) $(awk "/^(VmRSS|RssAnon|RssFile):/{printf \"%s \", \$2}" /proc/$SP/status) $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F", " -v p=$SP "\$1==p{print \$2}")"; sleep 1; done ) > $R/mem.log &
for i in $(seq 1 300); do curl -sf http://127.0.0.1:18412/health >/dev/null && break; sleep 2; done
log he start; python3 -I ~/p11/humaneval_run.py --base http://127.0.0.1:18412/v1 --model x --out $R/he > $R/he.log 2>&1; log "he $(tail -1 $R/he.log)"
kill $SP; log done
