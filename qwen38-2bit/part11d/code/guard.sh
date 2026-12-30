#!/bin/bash
# p11d guard: stop p11d-* jobs (and p11d containers) if a protected container appears, MemAvailable < 30 GB or disk free < 40 GB; log hot zones
PROTECTED_IMAGE=${PROTECTED_IMAGE:-big-model}   # name of another tenant whose start must pre-empt these jobs
while true; do
  ma=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo)
  ds=$(docker ps --format "{{.Names}} {{.Image}}" 2>/dev/null | grep -ci "$PROTECTED_IMAGE")
  df=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  if [ "$ma" -lt 30 ] || [ "$ds" -gt 0 ] || [ "$df" -lt 40 ]; then
    echo "$(date +%T) guard trip ma=$ma ds=$ds df=$df" >> ~/p11d/guard.log
    for u in $(systemctl --user list-units --plain --no-legend "p11d-*" | awk "{print \$1}" | grep -v p11d-guard); do systemctl --user stop "$u"; done
    for c in $(docker ps --format "{{.Names}}" | grep "^p11d-"); do docker kill "$c"; done
    sleep 20
  fi
  mt=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1)
  [ "$mt" -gt 95000 ] && echo "$(date +%T) hot zone ${mt}" >> ~/p11d/guard.log
  sleep 5
done
