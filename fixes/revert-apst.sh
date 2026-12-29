#!/bin/bash
# Re-enable NVMe APST with the kernel default (PM QoS latency tolerance 100000 us =
# nvme_core.default_ps_max_latency_us), and remove the boot unit.
set -e
sudo systemctl disable --now nvme-apst-off.service 2>/dev/null || true
echo 100000 | sudo tee /sys/class/nvme/nvme0/power/pm_qos_latency_tolerance_us >/dev/null
sudo rm -f /etc/systemd/system/nvme-apst-off.service
sudo systemctl daemon-reload
sudo nvme get-feature /dev/nvme0 -f 0x0c -H | head -3
echo "expect: APSTE: Enabled"
