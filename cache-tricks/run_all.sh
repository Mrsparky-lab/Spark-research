#!/bin/bash
# Part 6 pilot: the commands behind every number in README.md.
# Inputs: Part-3 checkpoints (small-models/) as CKPT_B / CKPT_C, TinyStories val.bin as VAL.
# Each job ran as a capped user unit, e.g.
#   systemd-run --user --unit=p6-<task> -p MemoryMax=40G -p CPUWeight=50 nice -n 10 <cmd>
# with p6guard.sh running alongside.
set -e
W=${W:-$HOME/p6}; mkdir -p $W/out
PY=${PY:-python3}
nvcc -O3 -arch=sm_121 -std=c++17 -o $W/p6mk p6mk.cu
nvcc -O3 -arch=sm_121 -o $W/gpu_bw gpu_bw.cu
gcc -O3 -march=armv8.6-a+dotprod+i8mm -pthread -o $W/cpu_drafter cpu_drafter.c -lm
# reference logits + PyTorch eager timing
for M in B C; do eval CK=\$CKPT_$M; $PY -I export_ref.py $CK $W/model_$M.bin --val $VAL > $W/out/export_$M.json; done
cd $W
# 6c + 6a (GPU)
./p6mk model_B.bin T2 synccost > out/synccost.jsonl
for F in T2 I8 BF16; do ./p6mk model_B.bin $F speed alternate concurrent > out/mk_B_$F.jsonl; done
./p6mk model_C.bin T2 speed alternate > out/mk_C_T2.jsonl
./p6mk model_C.bin BF16 speed > out/mk_C_BF16.jsonl
for F in T2 I8; do for P in off on; do
  sudo ncu --cache-control none --clock-control none --replay-mode application -k regex:k_mega --launch-skip 1 --launch-count 3 \
    --metrics lts__t_sector_hit_rate.pct,lts__t_sectors_srcunit_tex_op_read.sum,gpu__time_duration.sum --csv ./p6mk model_B.bin $F ncu $P > out/ncu_${F}_$P.csv
done; done
# 6d (CPU): X925 cores are 5-9 and 15-19 on this GB10; A725 are 0-4, 10-14
for c in 5 5,6 5,6,7,8,9 5,6,7,8,9,15,16,17,18,19 0,1,2,3,4; do ./cpu_drafter model_B.bin bench $c 128; done > out/cpu_B.jsonl
EV=cycles,instructions,l2d_cache_refill,ll_cache_miss_rd,ll_cache_rd,mem_access
sudo perf stat -x, -e $EV ./cpu_drafter model_B.bin bench 5,6,7,8,9 128 2> out/perf_bench_5t.csv
sudo perf stat -x, -e $EV ./cpu_drafter model_B.bin stream 5,6,7,8,9 3 2> out/perf_stream.csv
./gpu_bw 6 96 > out/intf_gpu_alone.jsonl
for job in "loop 5,6,7,8,9" "loop 5,6,7,8,9,15,16,17,18,19" "stream 5,6,7,8,9" "stream 5,6,7,8,9,15,16,17,18,19"; do
  set -- $job; ./cpu_drafter model_B.bin $1 $2 9 & sleep 1; ./gpu_bw 6 96; wait
done
# 6b
$PY -I vocab_shortlist.py out/vocab.json
