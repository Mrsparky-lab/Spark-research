#!/bin/bash
# wait until the GPU is free: no p3f run in progress and no compute apps
while true; do
  last=$(tail -1 ~/p3f/runs/status.txt 2>/dev/null)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [[ "$last" != *" start "* && "$last" != *resumed* ]] && [ "$apps" = 0 ]; then break; fi
  sleep 3
done
echo "$(date +%T) gpu free (p3f: $last)" >> ~/p11c/eval.log
