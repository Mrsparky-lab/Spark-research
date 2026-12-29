#!/bin/bash
# Part 7: what was run (one GB10 machine). Models and data come from Part 4's downloader
# (recall-on-demand/code/dl.py) into ~/p4-work; MBPP train/validation/prompt splits added to ~/p7-work/data/mbpp.
# Every job runs as a transient systemd unit with a memory cap, low CPU weight and nice 10, next to guard.sh.
set -e
cd ~/p7-work
PY=~/.venvs/moe-study/bin/python
job() { u=$1; shift; systemd-run --user --unit=p7-$u -p MemoryMax=$MEM -p CPUWeight=50 "$@" --working-directory=$HOME/p7-work nice -n 10 bash -c "$CMD"; }
systemd-run --user --unit=p7-guard -p CPUWeight=50 code/guard.sh
# 1) task stream + teacher (14B, greedy) answers for every task, once
MEM=90G CMD="$PY -I code/teacher.py > out/teacher.log 2>&1" job teacher
# 2) apprentice arms: apprentice.py <arm> <gate_frac> <rationale> <replay> <logall>, learning rate via P7_LR
arm() { MEM=24G CMD="$PY -I code/apprentice.py $1 $2 $3 $4 $5 > out/arm_$1.log 2>&1" job arm-$1 -E P7_LR=$6 \
        -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; }
arm main            0.5 0 1 0 2e-5     # "aggressive sleep"
arm main-lr5e-6     0.5 0 1 0 5e-6
arm main-lr1.5e-6   0.5 0 1 0 1.5e-6
arm logall-lr5e-6   0.5 0 1 1 5e-6     # log every teacher output (speculative mode sees them all)
arm noreplay-lr5e-6 0.5 0 0 0 5e-6
# (rationale arm: teacher.py also generates explain-then-answer outputs; this phase was stopped for time, see README)
# 3) analysis:  python3 code/analyze.py out > out/tables.md
