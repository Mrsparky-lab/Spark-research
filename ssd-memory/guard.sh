#!/bin/bash
: "${LLM_SERVER_PATTERN:=llm-server}"
# Part 5a guard: stop all p5-* user units if a production LLM server container appears (LLM_SERVER_PATTERN),
# MemAvailable < 30 GB, free disk < 30 GB, or any thermal zone > 95 C (log only for thermal).
LOG=$HOME/p5a/guard.log
echo "$(date +%T) guard start" >> "$LOG"
while true; do
  reason=""
  avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  [ "$avail_kb" -lt $((30*1024*1024)) ] && reason="MemAvailable ${avail_kb} kB < 30 GB"
  free_kb=$(df -k --output=avail "$HOME" | tail -1)
  [ "$free_kb" -lt $((30*1024*1024)) ] && reason="disk free ${free_kb} kB < 30 GB"
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qiE "${LLM_SERVER_PATTERN:-llm-server}" && reason="LLM server container running"
  t=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1)
  [ "$t" -gt 95000 ] && echo "$(date +%T) THERMAL ${t}" >> "$LOG"
  if [ -n "$reason" ]; then
    echo "$(date +%T) KILL: $reason" >> "$LOG"
    for u in $(systemctl --user list-units --plain --no-legend 'p5-*.service' | awk '{print $1}' | grep -v p5-guard); do
      systemctl --user stop "$u"
    done
  fi
  sleep 5
done
