# NVMe: APST wake-up latency, and turning APST off

## The problem

On our units the internal NVMe drive (`ESL01TBTLCZ-27J2-TYN`) ships with **Autonomous Power State Transition (APST) enabled**. Before the change, the APST table read back from both drives (`data/node-*/apst-table-before.txt`) was:

- PS0, PS1 or PS2 → **PS3 after 100 ms idle** (PS3 exit latency 3.5 ms)
- PS3 → **PS4 after 2,000 ms idle** (PS4 exit latency **45 ms**)

The kernel default `nvme_core.default_ps_max_latency_us = 100000` allows both states.

So a read that arrives after a short idle period pays a wake-up penalty. Workloads with bursty small reads see this as a latency spike on the first read of each burst. Examples are expert or KV spill to disk, session caches and memory-mapped indexes.

## Measurement

fio 3.36, 4 KiB random reads, `O_DIRECT`, `psync`, QD1, **read-only on the raw device** (`--readonly`). Each IO is followed by an idle "think time" of the stated length. We used 20 IOs per gap up to 1 s and 8 IOs for 3 s and 5 s. Separately, we ran three single reads, each after 30 s of idle. Source: `bench/nvme_lat.sh`. Raw data: `data/node-*/nvme/*.json`, with summaries in `data/node-*/nvme-summary-apst-{on,off}.txt`.

Completion latency in µs. "p50" is fio's median and "max" its maximum over the IOs in each run.

### APST on (factory state)

| Idle gap | node-a p50 / max | node-b p50 / max |
|---|---|---|
| 30 ms | 709 / 1,125 | 610 / **18,883** |
| 200 ms | 1,516 / 1,727 | 1,729 / 1,861 |
| 500 ms | 1,679 / 2,101 | 1,319 / 1,821 |
| 1 s | 1,221 / 1,949 | 1,139 / 1,904 |
| 3 s | 1,892 / **19,629** | 1,188 / **19,316** |
| 5 s | 1,745 / **19,695** | 1,794 / **19,796** |
| 30 s (3 single reads) | 1,215, 1,711, **19,659** | 1,607, 662, 1,603 |

### APST off

| Idle gap | node-a p50 / max | node-b p50 / max |
|---|---|---|
| 30 ms | 268 / 931 | 289 / 718 |
| 200 ms | 272 / 903 | 725 / 960 |
| 500 ms | 268 / 902 | 635 / 933 |
| 1 s | 330 / 719 | 268 / 934 |
| 3 s | 485 / 1,083 | 330 / 930 |
| 5 s | 206 / 928 | 342 / 939 |
| 30 s (3 single reads) | 1,084, 736, 306 | 1,115, 884, 630 |

### Steady state (no idle gaps)

| Test | APST on (node-a / node-b) | APST off (node-a / node-b) |
|---|---|---|
| QD1 4 KiB, psync, 10 s | 12,045 / 11,599 IOPS, mean 83 / 86 µs | 11,020 / 11,054 IOPS, mean 90 / 90 µs |
| QD32 4 KiB, io_uring | 140,104 / 137,109 IOPS | 140,604 / 137,085 IOPS |
| QD32 16 KiB, io_uring | 1,345 / 1,338 MiB/s | 1,353 / 1,337 MiB/s |

QD32 results are the same in both states. QD1 4 KiB was 5-8% lower in the APST-off runs. Each test was run only once, so we can't tell whether this is noise or a real effect.

### What the data shows

- **With APST on, reads after ≥3 s of idle have a maximum of ~19.3-19.8 ms on both drives.** That is consistent with an exit from PS4, though lower than the 45 ms the drive advertises. One ~18.9 ms read also occurred at a 30 ms gap on node-b. The typical (p50) read after 200 ms-5 s of idle is 1.1-1.9 ms, against about 85 µs steady state.
- **With APST off, the ~20 ms reads are gone.** The maximum is ≤1.1 ms at every gap we tested, and p50 is 0.2-0.7 ms.
- **There is still a wake-up cost of a few hundred µs** after idle compared with steady state, even with APST off. Our lab notes say `lspci` showed ASPM disabled on the NVMe link. The remaining cost may come from the drive's firmware or from host CPU idle states. We did not investigate.
- Caveat: while node-b's APST-off run was in its first minute, a filesystem scan (`find /`) was running on node-b. This probably explains node-b's higher p50 at the 200 ms and 500 ms gaps (725 and 635 µs, against about 270 µs on node-a).
- The sample counts are small (8-20 IOs per gap). The maximums tell you whether a spike happens, not how often.

## The fix

Write `0` to the controller's PM QoS latency tolerance:

```sh
echo 0 | sudo tee /sys/class/nvme/nvme0/power/pm_qos_latency_tolerance_us
sudo nvme get-feature /dev/nvme0 -f 0x0c -H | head -3   # expect: APSTE: Disabled
```

This goes through the kernel's own APST path: the kernel re-sends Set Features 0x0c with APST disabled. Unlike a one-off `nvme set-feature`, the setting is kept across controller resets. It doesn't survive a reboot, so `fixes/nvme-apst-off.service` re-applies it at boot. `fixes/revert-apst.sh` restores the default (100000 µs). See [fixes/README.md](../fixes/README.md).

An alternative is the kernel parameter `nvme_core.default_ps_max_latency_us=0`. It needs a reboot and applies to every NVMe controller. We did not test it.

Verified after the change on both nodes: `get-feature 0x0c` = `00000000`, "APSTE: Disabled" (`data/node-*/apst-after.txt`).

### Cost

The drive no longer enters PS3/PS4 when idle. **We did not measure the idle-power difference.** The drive's table gives PS2 1.5 W and PS3 0.05 W as maximum ratings. Actual idle draw in PS0-PS2 is not published for this drive. Our rough estimate is 1-2 W more per node at idle. Treat that as unverified.
