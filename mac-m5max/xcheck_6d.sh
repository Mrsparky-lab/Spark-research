#!/bin/bash
# Part 12 cross-check of Part 6d on Apple Silicon: does a cache-resident CPU drafter cost the
# GPU memory bandwidth? GPU job = MLX read stream over a 2 GiB bf16 array (bench_bw.py --seconds).
# CPU jobs = cpu_drafter_mac (synthetic model-B-shaped weights, 4.8 MB + 3.7 MB int8 head) in
# "loop" mode, or its DRAM-stream mode (512 MB per thread), at 5 / 6 / 12 threads.
# No core pinning on macOS: threads use QOS_CLASS_USER_INTERACTIVE (prefers P cores).
# Output: one JSON line per measurement in $OUT.
set -u
cd ~/mrsparky; . ./env.sh
OUT=${1:-results/xcheck_6d.jsonl}; : > $OUT
B=./cpu_drafter_mac; M=model_B_synth.bin
ac(){ while ! pmset -g batt | grep -q "AC Power"; do sleep 300; done; }
tag(){ python3 -c "import json,sys; d=json.loads(sys.argv[2]); d['case']=sys.argv[1]; print(json.dumps(d))" "$1" "$2" >> $OUT; }
cpus(){ seq -s, 0 $(($1-1)); }
ac
for t in 5 6 12; do tag "drafter_bench_t$t" "$($B $M bench $(cpus $t) 128)"; done
for rep in 1 2; do tag "gpu_alone_r$rep" "$(python bench_bw.py --gib 2 --seconds 8)"; done
for job in loop stream; do for t in 5 6 12; do
  ac
  tag "cpu_${job}_t${t}_alone" "$($B $M $job $(cpus $t) 8)"
  $B $M $job $(cpus $t) 10 > /tmp/p12_cpu.json & sleep 1
  tag "gpu_with_${job}_t${t}" "$(python bench_bw.py --gib 2 --seconds 8)"
  wait; tag "cpu_${job}_t${t}_withgpu" "$(cat /tmp/p12_cpu.json)"
  sleep 3
done; done
tag "gpu_alone_end" "$(python bench_bw.py --gib 2 --seconds 8)"
rm -f /tmp/p12_cpu.json
