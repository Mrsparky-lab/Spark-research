#!/bin/bash
# LLM_SERVER_PATTERN: regex for the container name(s) of a production LLM server that must take priority.
: "${LLM_SERVER_PATTERN:=llm-server}"
# Safety guard for Part 6 jobs: stop every p6-* user unit if the large-model
# server appears (see LLM_SERVER_PATTERN) or MemAvailable < 30 GB,
# and log (pause) if any thermal zone exceeds 95 C.
LOG=${1:-$HOME/p6/guard.log}
mkdir -p "$(dirname "$LOG")"
echo "$(date +%T) p6 guard start" >> "$LOG"
while true; do
  reason=""
  avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  [ "$avail_kb" -lt $((30 * 1024 * 1024)) ] && reason="MemAvailable ${avail_kb} kB < 30 GB"
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qiE "${LLM_SERVER_PATTERN:-llm-server}" && reason="LLM server container running"
  tmax=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1)
  [ "${tmax:-0}" -gt 95000 ] && reason="thermal zone ${tmax} mC > 95 C"
  if [ -n "$reason" ]; then
    echo "$(date +%T) KILL: $reason" >> "$LOG"
    for u in $(systemctl --user list-units --plain --no-legend 'p6-*.service' | awk '{print $1}' | grep -v p6-guard); do
      systemctl --user stop "$u"
    done
  fi
  sleep 5
done
