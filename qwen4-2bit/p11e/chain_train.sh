#!/bin/bash
# Part 11e: scale-only repair training, export to GGUF, llama.cpp evaluation (same as 11c)
cd ~/p11e
P=~/.venvs/p11e/bin/python
echo "$(date +%T) train start" >> ~/p11e/eval.log
$P -I scripts/train.py --data ~/p11e/data/tok --out ~/p11e/run1 --rows ${ROWS:-3072} --bs 8 --lr ${LR:-1e-3} --val-rows 66 --eval-every 96 --save-every 48 --status ~/p11e/train.status >> ~/p11e/train.log 2>&1
rc=$?; echo "$(date +%T) train rc=$rc" >> ~/p11e/eval.log; [ $rc = 0 ] || exit 1
$P -I scripts/export_scales.py ~/p11c/models/qwen4-2bit-gptq-q2_0/Qwen4-35B-A3B-P11C-gptq-00001-of-00003.gguf ~/p11e/run1/scales_fp16.pt ~/p11e/models/repaired run1 >> ~/p11e/eval.log 2>&1 || exit 1
~/p11e/scripts/eval.sh repaired-run1 ~/p11e/models/repaired/Qwen4-35B-A3B-P11E-run1-00001-of-00003.gguf
