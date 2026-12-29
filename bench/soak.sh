#!/bin/bash
# 10-minute register-resident FP8 tensor-core soak with 1 s telemetry.
# Usage: OUT=results/node-x ./soak.sh [seconds]
set -u
cd "$(dirname "$0")"
OUT=${OUT:-results/local}; mkdir -p "$OUT"; S=${1:-600}
nvidia-smi -q -d PERFORMANCE > "$OUT/soak-perf-before.txt"
nohup nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_slowdown,utilization.gpu --format=csv,noheader -l 1 > "$OUT/soak-smi.csv" 2>&1 & P1=$!
# columns: unix time, hottest /sys/class/thermal zone (milli-degC), mean scaling_cur_freq over all CPUs (kHz)
( while true; do echo "$(date +%s) $(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1) $(awk '{s+=$1} END{print s/NR}' /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq)"; sleep 1; done ) > "$OUT/soak-thermal.txt" & P2=$!
./bin/mmaladder 400000 soak "$S" > "$OUT/soak-tflops.jsonl"
kill $P1 $P2
nvidia-smi -q -d PERFORMANCE > "$OUT/soak-perf-after.txt"
