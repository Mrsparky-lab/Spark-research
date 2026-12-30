#!/bin/bash
# memsamp.sh OUT : MemAvailable (kB), GPU temp, SM clock, power every 1 s
while true; do echo "$(date +%s) $(awk "/MemAvailable/{print \$2}" /proc/meminfo) $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits | tr -d " ")"; sleep 1; done > $1
