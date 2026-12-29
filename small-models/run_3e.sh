#!/bin/bash
# Part 3e chain: one job at a time
cd ~/p3e
PY=~/.venvs/moe-study/bin/python
D=~/small-models-data/tok
run(){ n=$1; v=$2; s=$3
  [ -f runs/$n/summary.json ] && return
  echo "$(date +%T) start $n" >> chain.log
  $PY -I code/train.py --name $n --variant $v --layers 8 --dim 448 --lr 2e-3 --tokens 130e6 --seed $s --data $D --out ~/p3e/runs --max_minutes 60 > logs/$n.log 2>&1
  echo "$(date +%T) end $n rc=$?" >> chain.log
}
mkdir -p logs runs
run Qs_1234 quat_sym 1234
run Qa_1234 quat_asym 1234
run Qs_1235 quat_sym 1235
run Qa_1235 quat_asym 1235
run B_1235 ternary 1235
run Qs_1236 quat_sym 1236
run Qa_1236 quat_asym 1236
run B_1236 ternary 1236
echo "$(date +%T) CHAIN DONE" >> chain.log
