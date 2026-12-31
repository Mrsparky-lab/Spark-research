#!/bin/bash
NAME=$1; M=$2; R=~/p15/results/$NAME; P=~/.venvs/p15-exl3/bin/python; S=~/p15/scripts/exl3_eval.py; cd /tmp
$P -s $S kld --model $M --base ~/p11c/results/kld-base.bin > $R/kld.json 2> $R/kld.err; echo "$(date +%T) $NAME kld(v2) $(cat $R/kld.json)" >> ~/p15/eval.log
$P -s $S kld --model $M --base ~/p11c/results/kld-code-base.bin > $R/code.json 2> $R/code.err; echo "$(date +%T) $NAME code(v2) $(cat $R/code.json)" >> ~/p15/eval.log
