#!/bin/bash
# Disable NVMe APST on nvme0 now and at every boot. Records the current state first.
# No reboot needed. Undo with ./revert-apst.sh
set -euo pipefail
cd "$(dirname "$0")"
REC=${REC:-./apst-before-$(date +%Y%m%dT%H%M%S).txt}
{ date -Is; uname -r
  cat /sys/class/nvme/nvme0/power/pm_qos_latency_tolerance_us
  cat /sys/module/nvme_core/parameters/default_ps_max_latency_us
  sudo nvme get-feature /dev/nvme0 -f 0x0c -H
  sudo nvme id-ctrl /dev/nvme0 | grep -E '^(mn|apsta|ps +[0-9])'
} > "$REC" 2>&1
echo "before-state saved to $REC"
sudo install -m 0644 nvme-apst-off.service /etc/systemd/system/nvme-apst-off.service
sudo systemctl daemon-reload
sudo systemctl enable --now nvme-apst-off.service
sudo nvme get-feature /dev/nvme0 -f 0x0c -H | head -3
echo "expect: APSTE: Disabled"
