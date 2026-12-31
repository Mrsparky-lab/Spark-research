#!/bin/bash
# Part 11e: teacher check (ppl on 8 wiki chunks) then top-32 teacher logits for val + first N train rows
cd ~/p11e
P=~/.venvs/p11e/bin/python
echo "$(date +%T) teacher validate start" >> ~/p11e/eval.log
$P -I scripts/validate.py --experts teacher --chunks 8 --out ~/p11e/val/teacher > ~/p11e/val/teacher.log 2>&1
echo "$(date +%T) teacher validate rc=$? $(grep chunk\":\ 8 ~/p11e/val/teacher.log | cut -c1-80)" >> ~/p11e/eval.log
$P -I scripts/teacher_logits.py --data ~/p11e/data/tok --rows ${ROWS:-3072} --bs 8 --status ~/p11e/teacher.status > ~/p11e/teacher.log 2>&1
echo "$(date +%T) teacher logits rc=$?" >> ~/p11e/eval.log
