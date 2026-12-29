#!/bin/bash
# LLM_SERVER_PATTERN: regex for the container name(s) of a production LLM server that must take priority.
: "${LLM_SERVER_PATTERN:=llm-server}"
# Part 4 safety guard: stop all p4-* job units if the large model server appears
# (see LLM_SERVER_PATTERN) or MemAvailable drops below 30 GB.
LOG=${1:-$HOME/p4-work/out/guard.log}
echo "$(date +%T) p4 guard start" >> "$LOG"
while true; do
  reason=""
  avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if [ "$avail_kb" -lt $((30 * 1024 * 1024)) ]; then reason="MemAvailable ${avail_kb} kB < 30 GB"; fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qiE "${LLM_SERVER_PATTERN:-llm-server}"; then reason="LLM server container running"; fi
  if [ -n "$reason" ]; then
    echo "$(date +%T) KILL: $reason" >> "$LOG"
    for u in $(systemctl --user list-units --plain --no-legend 'p4-*.service' | awk '{print $1}' | grep -v p4-guard); do
      systemctl --user stop "$u"
    done
  fi
  sleep 5
done
