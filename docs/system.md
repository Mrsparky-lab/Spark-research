# System under test

Two NVIDIA DGX Spark (GB10) units, called **node-a** and **node-b** in this repository. They are connected back to back with one QSFP cable per ConnectX-7 port (two "rails"), with no switch. Everything here was measured on 27 December 2026, between 20:03 and 20:49 UTC, with no other GPU work running on either node.

## Software versions (from the raw files)

| Item | Value | Source in `data/` |
|---|---|---|
| NVIDIA driver | 580.196.07 | `node-*/soak-perf-before.txt` |
| CUDA (driver API) | 13.0 | same |
| Compiler used for the benchmarks | nvcc from CUDA 13.0, `-gencode arch=compute_121a,code=sm_121a` | `bench/build.sh` |
| Linux kernel | 7.0.0-1027-nvidia (both nodes) | `node-*/apst-before.txt` |
| NCCL | 2.32.7 (reports `+cuda13.5`) | `node-b/nccl-rank0.jsonl`, first line |
| fio | 3.36 | `node-*/nvme/*.json` |
| perftest | version not recorded | `node-b/roce/*.txt` |
| GPU VBIOS | 9A.0B.2D.00.00 | recorded afterwards (`nvidia-smi -q`) |
| ConnectX-7 firmware | 28.50.1002 on both rails, both nodes | recorded afterwards |
| DGX OS | node-a: SWBUILD 7.2.3, OTA 7.3.1; node-b: SWBUILD 7.3.1, OTA 7.4.0 | recorded afterwards |

**The two nodes were on different DGX OS update levels** (OTA 7.3.1 vs 7.4.0) although the kernel, driver, VBIOS and NIC firmware matched. We did not see a performance difference that we could attribute to this, but anyone reproducing two-node results should align both nodes first.

**Driver versions matter on GB10.** At least one public report describes a large end-to-end inference regression between drivers 580.142 and 580.159.03, while raw GEMM throughput was unchanged ([r0b0tlab/deepseek-v4-flash-nvfp4-gb10-benchmark](https://github.com/r0b0tlab/deepseek-v4-flash-nvfp4-gb10-benchmark), "Known Issue: Driver Regression"). The same report says 580.159.03 changed the RoCE GID ordering, so NCCL fell back to TCP unless `NCCL_IB_GID_INDEX=3` was set. We used GID index 3 for all perftest runs. We have not tested other drivers, so compare our numbers with yours only when the driver versions match.

## Hardware as reported by the device

From `cudaGetDeviceProperties` / `cudaDeviceGetAttribute` (`node-*/membw.jsonl`, first line):

- GPU: NVIDIA GB10, compute capability 12.1, **48 SMs**
- L2: **25,165,824 B (24 MiB)**
- Max opt-in shared memory per block: **101,376 B**
- `pageableMemoryAccess = 1`, `pageableMemoryAccessUsesHostPageTables = 1` (ATS: GPU kernels can dereference ordinary `malloc` memory)
- `asyncEngineCount = 1`. NVIDIA's hardware overview lists 2 copy engines. We report the attribute as returned and have not looked into the difference.

The GPU's default application clock is 2,418 MHz and the maximum is 3,003 MHz. No clocks were locked. Under tensor load the SM clock ran at roughly 2.48-2.59 GHz (`node-*/soak-smi.csv`, `node-b/clk-mma.csv`).

The CPU has 10 Cortex-X925 cores and 10 Cortex-A725 cores. On our units `lscpu` numbered them as follows: cores 0-4 and 10-14 are A725, cores 5-9 and 15-19 are X925. The single-thread results (`node-*/cpu-stream.jsonl`) agree with this: core 9 is faster than core 2.

NVMe (both nodes): model `ESL01TBTLCZ-27J2-TYN`, 1 TB, PCIe 4.0 x4. Power-state table from `nvme id-ctrl` (`node-*/apst-before.txt`):

| PS | Max power | Entry latency | Exit latency |
|---|---|---|---|
| 0 | 6.00 W | 0 | 0 |
| 1 | 3.00 W | 0 | 0 |
| 2 | 1.50 W | 0 | 0 |
| 3 | 0.05 W (non-operational) | 1.5 ms | 3.5 ms |
| 4 | 0.005 W (non-operational) | 5 ms | 45 ms |

Kernel command line: stock DGX OS, with no `nvme_core` or `pcie_aspm` options (`node-*/apst-before.txt`; the root UUID has been removed).

## What is not recorded

- The DGX OS, VBIOS and ConnectX-7 firmware versions above were recorded after the measurement session, not with the raw data. UEFI versions were not recorded.
- The NCCL environment variables used for the NCCL run were not saved with the output. Our run notes say both HCAs were used.
