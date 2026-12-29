# Thermal and clock behaviour under sustained tensor load

## Test

- **10 minutes (600 s) of the register-resident FP8 `mxf8f6f4` (unit-scale) kernel**, run on both nodes at the same time. Each kernel launch takes about 40 ms, and the TFLOPS of every launch is logged.
- Default clocks: no locks and no power or clock caps. Room temperature was not recorded. Both units sat in their normal desk position.
- Telemetry once a second: `nvidia-smi` (SM clock, power, temperature, active clock-event reasons, SW power cap, thermal slowdown flags) and the hottest `/sys/class/thermal` zone.

Source: `bench/soak.sh`. Raw data: `data/node-*/soak-*.{jsonl,csv,txt}`. To reproduce the numbers below, run `python3 -I tools/summarise.py`.

## Results

| | node-a | node-b |
|---|---|---|
| TFLOPS, first minute → last minute | 250.4 → 245.8 (−1.8%) | 247.0 → 244.4 (−1.1%) |
| SM clock, mean (min) | 2,528 MHz (2,483) | 2,499 MHz (2,476) |
| GPU power (nvidia-smi), mean | 62.1 W | 59.4 W |
| GPU temperature, start → end | 51 → 71 °C | 50 → 71 °C |
| Hottest thermal zone (any) | 80.7 °C | 77.7 °C |
| Active clock-event reasons while busy | **none (0x0) in every sample** | **none (0x0) in every sample** |
| "SW Power Capping" counter, increase during the 600 s | +0.004 s | +1.02 s |

The only non-zero reason sample on node-a was the idle sample taken before the load started (`0x4`, SW power cap).

**On this workload we saw no throttling.** Clocks stayed at about 2.5 GHz for 10 minutes. The GPU settled at 71 °C, and throughput fell by 1-2% as it warmed.

### Combined CPU + GPU load (node-b only, 3 minutes)

The same FP8 kernel ran while an all-core CPU STREAM ran at the same time: mean 243.2 TFLOPS, about 1% below the GPU-only soak. SM clock 2,478 MHz, maximum GPU temperature 80 °C, no clock-event reasons. The CPU-side output of this run was not saved. Only the GPU-side files are in `data/node-b/combo-*`.

### The "SW Power Capping" counter

`nvidia-smi -q -d PERFORMANCE` shows a very large cumulative "SW Power Capping" time on both units: about 26,900 s. During the 600 s soak it grew by only 0.004 s on node-a and 1.02 s on node-b. Between the end of the soak and the start of the combined run on node-b (about 15 s of idle), it grew by about 5 s (compare `node-b/soak-perf-after.txt` with `node-b/combo-perf-before.txt`). **The counter appears to tick mainly while the GPU is idle.** A large value on its own does not mean the GPU was power-limited under load.

## Limitations

- **The workload is register-only, with constant operands.** It doesn't touch DRAM, and its switching activity is low, so its power draw (~60 W) is probably lower than a real GEMM's or a DRAM-bound decode's. Others report that long, large GEMMs do throttle on GB10 (nvfp4bench reports thermal throttling on ≥8192³ shapes; [t/373618](https://forums.developer.nvidia.com/t/373618)). **"No throttling" applies only to this test.**
- No DRAM-bound soak was run, and no clock-capped variants were tested.
- Ambient temperature and airflow were not controlled or recorded.
