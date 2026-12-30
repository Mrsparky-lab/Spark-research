#!/bin/bash
# p11b guard: stop p11b-* jobs if a protected production container appears (name pattern in $GUARD_PATTERN), MemAvailable < 30 GB or disk free < 35 GB; log hot zones
while true; do
  ma=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo)
  ds=$(docker ps --format "{{.Names}} {{.Image}}" 2>/dev/null | grep -ci "${GUARD_PATTERN:-production-llm}")
  df=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  if [ "$ma" -lt 30 ] || [ "$ds" -gt 0 ] || [ "$df" -lt 35 ]; then
    echo "$(date +%T) guard trip ma=$ma ds=$ds df=$df" >> ~/p11b/guard.log
    for u in $(systemctl --user list-units --plain --no-legend "p11b-*" | awk "{print \$1}" | grep -v p11b-guard); do systemctl --user stop "$u"; done
  fi
  mt=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1)
  [ "$mt" -gt 95000 ] && echo "$(date +%T) hot zone ${mt}" >> ~/p11b/guard.log
  sleep 5
done
