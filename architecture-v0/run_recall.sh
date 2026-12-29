#!/bin/bash
cd ~/p10
while systemctl --user is-active -q p10-chain; do sleep 20; done
for n in A B V0 V0_nohybrid V0_noternary V0_nomem V0_deepthin; do
  [ -f bench/recall_$n.json ] && continue
  echo "$(date +%T) recall $n" >> chain.log
  ~/.venvs/moe-study/bin/python -I code/recall_v0.py --ckpt runs/$n/ckpt.pt --data ~/small-models-data/tok --out bench/recall_$n.json > logs/recall_$n.log 2>&1
done
echo "$(date +%T) RECALL DONE" >> chain.log
