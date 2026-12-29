#!/bin/bash
# Part 10 chain on one Spark, one GPU job at a time
cd ~/p10
PY=~/.venvs/moe-study/bin/python
D=~/small-models-data/tok
T=code/train_v0.py
log(){ echo "$(date +%T) $*" >> chain.log; }
tr(){ n=$1; shift; [ -f runs/$n/summary.json ] && return; log "start $n"; $PY -I $T --name $n --data $D --out ~/p10/runs "$@" > logs/$n.log 2>&1; log "end $n rc=$?"; }
# LR check for the full v0 (6M tokens, own cosine)
for lr in 1e-3 2e-3 4e-3; do
  n=lr_$lr; [ -f lr/$n/summary.json ] || { log "lrcheck $lr"; $PY -I $T --name $n --lr $lr --tokens 6e6 --eval_every 1e9 --data $D --out ~/p10/lr > logs/$n.log 2>&1; }
done
LR=$($PY -I -c "
import json
r={lr:json.load(open(f'lr/lr_{lr}/summary.json'))['final_val_loss'] for lr in ['1e-3','2e-3','4e-3']}
print(min(r,key=r.get))")
LRD=$($PY -I -c "print(float('$LR')/2)")
log "chosen lr ternary=$LR dense=$LRD"
tr A    --quant dense --pattern AAAAAAAA --pos learned --mem_layers "" --lr 1e-3
tr V0   --quant ternary --pattern MMMAMMMA --pos none --mem_layers 5 --lr $LR
tr V0_noternary --quant dense --pattern MMMAMMMA --pos none --mem_layers 5 --lr $LRD
tr V0_nohybrid  --quant ternary --pattern AAAAAAAA --pos none --mem_layers 5 --lr $LR
tr V0_nomem     --quant ternary --pattern MMMAMMMA --pos none --mem_layers "" --lr $LR
tr V0_deepthin  --quant ternary --pattern MMMAMMMAMMMAMMMA --dim 320 --pos none --mem_layers 10 --lr $LR
tr B    --quant ternary --pattern AAAAAAAA --pos learned --mem_layers "" --lr 2e-3
for n in A V0 V0_nohybrid V0_noternary V0_nomem V0_deepthin B; do
  [ -f bench/$n.json ] && continue; mkdir -p bench
  log "bench $n"; $PY -I code/bench_v0.py --ckpt runs/$n/ckpt.pt --data $D --out bench/$n.json > logs/bench_$n.log 2>&1; log "bench end $n rc=$?"
done
log "CHAIN DONE"
