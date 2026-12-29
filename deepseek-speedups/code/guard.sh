#!/bin/bash
: "${LLM_SERVER_PATTERN:=llm-server}"
# Part 8a-prep safety guard: stop all p8-* job units if a production LLM server container appears
# (LLM_SERVER_PATTERN), MemAvailable drops below 30 GB, or the root disk drops below 30 GB free.
LOG=${1:-$HOME/p8a-work/out/guard.log}
echo "$(date +%T) p8 guard start" >> "$LOG"
while true; do
  reason=""
  avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if [ "$avail_kb" -lt $((30 * 1024 * 1024)) ]; then reason="MemAvailable ${avail_kb} kB < 30 GB"; fi
  free_kb=$(df -k --output=avail / | tail -n1)
  if [ "$free_kb" -lt $((30 * 1024 * 1024)) ]; then reason="disk free ${free_kb} kB < 30 GB"; fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qiE "${LLM_SERVER_PATTERN:-llm-server}"; then reason="LLM server container running"; fi
  if [ -n "$reason" ]; then
    echo "$(date +%T) KILL: $reason" >> "$LOG"
    for u in $(systemctl --user list-units --plain --no-legend 'p8-*.service' | awk '{print $1}' | grep -v p8-guard); do
      systemctl --user stop "$u"
    done
  fi
  sleep 5
done
