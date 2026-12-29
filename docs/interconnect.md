# ConnectX-7 RoCE between two Sparks (direct cable, no switch)

## Setup

- Two QSFP cables, one per port: rail 1 `rocep1s0f1`, rail 2 `roceP2p1s0f1`. Each rail has its own /24 subnet. In the raw files these are written as `10.0.1.x` and `10.0.2.x`, replacing our real link addresses.
- Both ports report a 200 Gb/s link rate. According to our lab notes, `lspci` showed each CX-7 PCIe function at **Gen5 x4** (32 GT/s x4, about 126 Gb/s raw per function).
- perftest with RoCEv2 GID index 3 and MTU 4096. Node-b is the client, node-a the server. The TCP handshake went over a separate management network (`bench/roce.sh`). The RDMA traffic itself used the named devices.
- `ib_write_lat` and `ib_send_lat` report half the round-trip time, i.e. a one-way latency. Below we use the `t_typical` column.

Raw data: `data/node-b/roce/*.txt`. QPNs, PSNs, RKeys and virtual addresses have been removed from the headers.

## Latency (one-way, µs, `t_typical`)

| Message | write_lat, X925 pinned | write_lat, unpinned | write_lat, **A725 pinned** | write_lat rail 2, X925 | send_lat, X925 |
|---|---|---|---|---|---|
| 2 B | 1.45 | **1.44** | 1.76 | 1.46 | 1.40 |
| 256 B | 2.14 | 2.13 | 2.41 | 2.15 | 2.19 |
| 1 KiB | 2.34 | 2.34 | 2.62 | 2.38 | 2.36 |
| 4 KiB | 2.90 | 2.93 | 3.20 | 2.96 | 2.94 |
| 16 KiB | 4.46 | 4.46 | 4.67 | 4.58 | 4.58 |
| 64 KiB | 8.71 | 8.62 | 8.86 | 8.59 | 8.66 |
| 1 MiB | 81.93 | 81.92 | 82.24 | 82.00 | 81.94 |

- **The small-message floor is about 1.4-1.45 µs one way.** The jump between 128 B and 256 B matches the inline-data limit perftest reports (220 B for write_lat, 236 B for send_lat).
- **CPU pinning:** pinning both ends to an X925 core (core 9) is no better than leaving them unpinned. Pinning both ends to an A725 core (core 2) adds **about 0.3 µs** up to 4 KiB. Above ~16 KiB the difference disappears. If you run a busy-polling proxy thread, keep it off the A725 cores; pinning it to an X925 core is not expected to beat the scheduler's default.
- Rail 2 behaves like rail 1.

## Bandwidth (`ib_write_bw`, average Gb/s)

| Test | Result |
|---|---|
| Rail 1, 4 MiB messages, 4 QPs, 5 s | **111.88** |
| Rail 2, 4 MiB messages, 4 QPs, 5 s | **111.87** |
| Rail 1, 1 QP, size sweep | 101.6 at 4 KiB, 106.8 at 8 KiB, 108-109 from 16 KiB up |

- **Each port tops out at about 112 Gb/s.** That is consistent with the Gen5 x4 PCIe link per function, not with the 200 Gb/s port rate.
- **We ran the two rails one at a time, not together.** Whether both rails together reach ~2 x 112 Gb/s was **not measured** here.

## NCCL, 2 ranks (one GPU per node), bf16

Raw data: `data/node-b/nccl-rank0.jsonl`. Source: `bench/ncclar.cu`. The program is a minimal two-process test without MPI; the unique ID is passed in a shared file.

| Bytes per rank | All-reduce eager / graph (µs) | All-gather eager / graph (µs) |
|---|---|---|
| 256 B | 14.1 / 13.0 | 10.2 / 11.5 |
| 1 KiB | 15.0 / 14.3 | 10.5 / 9.9 |
| 4 KiB | **16.0 / 15.8** | 12.3 / 15.8 |
| 16 KiB | **20.0 / 20.5** | 20.1 / 15.3 |
| 64 KiB | 49.3 / 30.9 | 52.2 / 51.6 |
| 256 KiB | 75.9 / 58.6 | 43.5 / 44.9 |
| 1 MiB | **665.6 / 515.5** (anomaly) | 189.4 / 194.6 |
| 4 MiB | 340.6 / 335.4 | 285.2 / 286.5 |
| 16 MiB | 812.9 / 800.3 (20.6 GB/s) | 883.6 / 897.2 |
| 64 MiB | 3,377.6 / 3,425.9 (19.9 GB/s) | 4,153.2 / 4,232.3 |

- "Eager" is the mean of 500 back-to-back calls (50 above 1 MiB), after 20 warm-up calls. "Graph" is the same number of calls captured in one CUDA graph and replayed once.
- **The 1 MiB all-reduce is slower than the 4 MiB one.** This looks like a poor NCCL algorithm or protocol choice at that size. We did not investigate, and we did not try `NCCL_ALGO`/`NCCL_PROTO` overrides.
- 10 KiB was not measured directly. It falls between the 4 KiB (16 µs) and 16 KiB (20 µs) points.
- The GB/s column in the raw file is labelled `busbw_GBps_eager`, but it is actually bytes per rank divided by time. For 2 ranks this equals NCCL's bus bandwidth for all-reduce.
- The NCCL environment variables were not saved with this run (see [system.md](system.md)).

### Comparison with community numbers

[t/385049](https://forums.developer.nvidia.com/t/385049) reports that NCCL's ring costs **75-90 µs at 10 KiB** (90.6-92.4 µs for BF16 all-reduce, one channel). That measurement was on a **four-Spark ring**, not a two-node direct link, so it is not directly comparable with our ~16-20 µs. The same post reports 16.9 µs for a custom one-shot all-reduce at 10 KiB on that ring, and 16-19 µs in a direct mode on three Sparks.
