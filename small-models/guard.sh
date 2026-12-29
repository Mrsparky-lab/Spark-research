#!/bin/bash
# LLM_SERVER_PATTERN: regex for the container name(s) of a production LLM server that must take priority.
: "${LLM_SERVER_PATTERN:=llm-server}"
# Safety guard: stop all small-model jobs (user units named sm-*) if the
# large model server comes back (see LLM_SERVER_PATTERN) or if
# free memory drops below 30 GB. Run it as its own small user unit.
LOG=${1:-$HOME/small-models-runs/guard.log}
mkdir -p "$(dirname "$LOG")"
echo "$(date +%T) guard start" >> "$LOG"
while true; do
  reason=""
  avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if [ "$avail_kb" -lt $((30 * 1024 * 1024)) ]; then reason="MemAvailable ${avail_kb} kB < 30 GB"; fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qiE "${LLM_SERVER_PATTERN:-llm-server}"; then reason="LLM server container running"; fi
  if [ -n "$reason" ]; then
    echo "$(date +%T) KILL: $reason" >> "$LOG"
    for u in $(systemctl --user list-units --plain --no-legend 'sm-*.service' | awk '{print $1}' | grep -v sm-guard); do
      systemctl --user stop "$u"
    done
  fi
  sleep 5
done
