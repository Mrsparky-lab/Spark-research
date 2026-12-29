# Fix: disable NVMe APST on DGX Spark

**Why:** with the factory APST settings, a 4 KiB read after a few seconds of idle can take ~20 ms instead of ~0.1-1 ms. See [docs/nvme-apst.md](../docs/nvme-apst.md) for the data.

**What it does:** writes `0` to `/sys/class/nvme/nvme0/power/pm_qos_latency_tolerance_us`. The kernel then re-sends the APST feature with APST disabled. A oneshot systemd unit re-applies the setting at boot. There is no reboot and no kernel command-line change. The setting survives controller resets.

**Cost:** the drive no longer drops into its low-power idle states (PS3/PS4). We did not measure the idle-power difference. Our estimate is roughly 1-2 W per unit.

## Check the current state

```sh
sudo nvme get-feature /dev/nvme0 -f 0x0c -H | head -3     # APSTE: Enabled / Disabled
cat /sys/class/nvme/nvme0/power/pm_qos_latency_tolerance_us
sudo nvme id-ctrl /dev/nvme0 | grep -E '^ps '             # power states and exit latencies
```

## Apply

```sh
./apply-apst-off.sh
```

This saves a before-state record next to the script, then installs and enables `nvme-apst-off.service`, and prints the new APST state. You should see `APSTE: Disabled`.

To do it by hand instead:

```sh
sudo install -m 0644 nvme-apst-off.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nvme-apst-off.service
```

## Revert

```sh
./revert-apst.sh
```

This disables and removes the unit and writes the kernel default (100000 µs) back. You should see `APSTE: Enabled`.

## Notes

- This assumes a single drive at `nvme0`. Change the path in the unit if yours differs.
- `systemctl stop nvme-apst-off.service` also restores 100000 µs, through `ExecStop`.
- An alternative is the kernel parameter `nvme_core.default_ps_max_latency_us=0`. It needs a reboot and affects all NVMe controllers. We have not tested it on GB10.
- We tested this on driver 580.196.07 and kernel 7.0.0-1027-nvidia only.
- Provenance: `nvme-apst-off.service` and `revert-apst.sh` are the files we used, with only the description and comments changed. `apply-apst-off.sh` is a convenience wrapper written afterwards; it does the same steps we did by hand, but we have not run it as-is.
