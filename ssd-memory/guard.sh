#!/bin/bash
# Guard for one research part: stop all <PREFIX>-* user units (except <PREFIX>-guard) if a production
# LLM server container appears (LLM_SERVER_PATTERN), MemAvailable < 30 GB, or free disk < 30 GB.
# Thermal zones > 95 C are logged. Usage: guard.sh <prefix> <logfile>
: "${LLM_SERVER_PATTERN:=llm-server}"
PREFIX=${1:-p5}; LOG=${2:-$HOME/guard.log}
echo "$(date +%T) guard start ($PREFIX)" >> "$LOG"
while true; do
  reason=""
  avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  [ "$avail_kb" -lt $((30*1024*1024)) ] && reason="MemAvailable ${avail_kb} kB < 30 GB"
  free_kb=$(df -k --output=avail "$HOME" | tail -1)
  [ "$free_kb" -lt $((30*1024*1024)) ] && reason="disk free ${free_kb} kB < 30 GB"
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qiE "$LLM_SERVER_PATTERN" && reason="LLM server container running"
  t=$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1)
  [ "$t" -gt 95000 ] && echo "$(date +%T) THERMAL ${t}" >> "$LOG"
  if [ -n "$reason" ]; then
    echo "$(date +%T) KILL: $reason" >> "$LOG"
    for u in $(systemctl --user list-units --plain --no-legend "${PREFIX}-*.service" | awk '{print $1}' | grep -v "${PREFIX}-guard"); do
      systemctl --user stop "$u"
    done
  fi
  sleep 5
done
