#!/bin/bash
# Part 7b recipe: ONE GPU job at a time. Teacher first (answers + chat + explain-then-answer rationales),
# then each apprentice arm in sequence. Run the guard alongside: LLM_SERVER_PATTERN=<your server name> code/guard.sh
cd "${P7_WORK:-$HOME/p7b-work}"
PY=${PY:-python3}
arm() {  # name gate_frac rationale replay logall lr [lora_rank] [days]
  systemd-run --user --wait --collect --unit=p7-arm-$1 -p MemoryMax=24G -p CPUWeight=50 \
    -E P7_LR=$6 -E P7_LORA=${7:-0} -E P7_DAYS=${8:-6} -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --working-directory="$PWD" nice -n 10 bash -c "$PY -I code/apprentice.py $1 $2 $3 $4 $5 > out/arm_$1.log 2>&1"
  echo "$(date +%T) arm $1 exit $?" >> out/launch.log
}
while systemctl --user is-active --quiet p7-teacher; do sleep 10; done
grep -q stream_rat out/teacher_ref.json || { echo "$(date +%T) teacher failed" >> out/launch.log; exit 1; }
echo "$(date +%T) teacher done; mini LoRA dry run" >> out/launch.log
systemd-run --user --wait --collect --unit=p7-mini -p MemoryMax=24G -E P7_MINI=1 -E P7_LR=1e-4 -E P7_LORA=16 \
  --working-directory="$PWD" bash -c "$PY -I code/apprentice.py mini 0.5 1 1 0 > out/arm_mini.log 2>&1" \
  || { echo "$(date +%T) mini failed" >> out/launch.log; exit 1; }
# (1) rationale vs answer-only (answer-only re-run so both see the same regenerated teacher outputs)
arm rat-lr1.5e-6 0.5 1 1 0 1.5e-6
arm ans-lr1.5e-6 0.5 0 1 0 1.5e-6
arm rat-lr5e-6   0.5 1 1 0 5e-6
arm ans-lr5e-6   0.5 0 1 0 5e-6
# (2) LoRA vs full fine-tune (answer-only, replay on)
arm lora16-lr1e-4 0.5 0 1 0 1e-4 16
arm lora64-lr1e-4 0.5 0 1 0 1e-4 64
# (3) gate stress test: a deliberately destructive sleep (Part 7's lr 2e-5) for 3 days
arm stress-lr2e-5 0.5 0 1 0 2e-5 0 3
echo "$(date +%T) all arms done" >> out/launch.log
# no-learning control against the regenerated teacher outputs (day-0 apprentice on every day's tasks)
systemd-run --user --wait --collect --unit=p7-control -p MemoryMax=24G -E P7_THR_ARM=ans-lr5e-6 \
  --working-directory="$PWD" bash -c "$PY -I code/control.py > out/control.log 2>&1"
echo "$(date +%T) control exit $?" >> out/launch.log
