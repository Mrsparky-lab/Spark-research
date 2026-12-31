#!/bin/bash
# p15 guard (second node) v2: kill p15-* job units if a protected-workload container appears, MemAvailable < 30 GB or disk free < 32 GB.
# Thermal: zone >= 89 C -> SIGSTOP the CPU-heavy units (builds, CPU quantisation) first and hold them for >= 60 s;
# if still >= 92 C after that, stop all job units. Resume when < 80 C for 30 s.
L=~/p15/logs/guard.log; level=0; since=0; cool=0
units(){ systemctl --user list-units --type=service --state=running --no-legend "p15-*" | awk "{print \$1}" | grep -v p15-guard; }
cpu_units(){ units | grep -E "build|chain2|sharedbasis"; }
while true; do
  ma=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); dfg=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
  dsv=$(docker ps --format "{{.Names}}" 2>/dev/null | grep -c protected-workload)
  t=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1); t=$((t/1000)); now=$(date +%s)
  if [ "$dsv" != 0 ] || [ $ma -lt 30 ] || [ $dfg -lt 32 ]; then
    for u in $(units); do systemctl --user kill -s KILL $u; systemctl --user stop $u; echo "$(date +%T) KILL $u mem=$ma disk=$dfg dsv=$dsv" >> $L; done
  fi
  if [ $t -ge 89 ] && [ $level = 0 ]; then for u in $(cpu_units); do systemctl --user kill -s STOP $u; done; level=1; since=$now; echo "$(date +%T) PAUSE-CPU temp=$t" >> $L; fi
  if [ $t -ge 92 ] && [ $level = 1 ] && [ $((now-since)) -ge 60 ]; then for u in $(units); do systemctl --user kill -s STOP $u; done; level=2; echo "$(date +%T) PAUSE-ALL temp=$t" >> $L; fi
  if [ $t -lt 80 ]; then cool=$((cool+10)); else cool=0; fi
  if [ $level -gt 0 ] && [ $cool -ge 30 ] && [ $((now-since)) -ge 60 ]; then for u in $(units); do systemctl --user kill -s CONT $u; done; level=0; echo "$(date +%T) RESUME temp=$t" >> $L; fi
  sleep 10
done
