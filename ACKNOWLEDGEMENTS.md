# Acknowledgements and prior work

We compared our numbers with, or learned methods from, the work below. Their numbers are quoted as published, from one or a few units each, and we have not verified them. Links were checked on 28 Dec 2026.

- **secYOUre/nvfp4bench**, "GB10 really does hit ~1 PFLOP NVFP4 (2:4 sparse)": NVIDIA forum [t/373618](https://forums.developer.nvidia.com/t/373618), code at <https://github.com/secYOUre/nvfp4bench>. Source of the register-resident MMA ladder method, the `-gencode arch=compute_121a,code=sm_121a` gotcha, and the triad bandwidth figures (200-213 GB/s) in the replies.
- **parallelArchitect and azampatti**, "GB10 Hardware Baseline - First Direct Measurements and Findings": [t/367851](https://forums.developer.nvidia.com/t/367851). PTX-level latency, coherence and bandwidth probes (driver 580.142). Related tool: <https://github.com/parallelArchitect/gb10-kernel-probe>.
- **"Detailed Compute Performance Metrics for DGX Spark"**: [t/351993](https://forums.developer.nvidia.com/t/351993). Includes a community mmapeak run (<https://github.com/ReinForce-II/mmapeak>) with per-type tensor throughput.
- **baristankut**, "SM121 CUTLASS Kernel Optimization Results: NVFP4 356 TFLOPS": [t/359960](https://forums.developer.nvidia.com/t/359960). Real CUTLASS GEMM throughput (NVFP4 356, FP8 188 TFLOPS) and the 101,376 B shared-memory limit.
- **flash3 and others**, "FP4 on DGX Spark - Why It Doesn't Scale Like You'd Expect": [t/360142](https://forums.developer.nvidia.com/t/360142). End-to-end discussion of FP8 vs FP4 scaling.
- **christopher_owen**: [t/386823](https://forums.developer.nvidia.com/t/386823) (sustained ~235 GB/s GPU reads, with a Chips and Cheese figure of 231 GB/s quoted there) and [t/385049](https://forums.developer.nvidia.com/t/385049) (NCCL and one-shot collectives on multi-Spark rings).
- **r0b0tlab/deepseek-v4-flash-nvfp4-gb10-benchmark**: <https://github.com/r0b0tlab/deepseek-v4-flash-nvfp4-gb10-benchmark>. Reports a driver 580.142 → 580.159.03 regression and a RoCE GID-index change.
- NVIDIA DGX Spark User Guide, hardware overview: <https://docs.nvidia.com/dgx/dgx-spark/hardware.html>.

Corrections are welcome, especially if your numbers differ from ours.

## Models and datasets used in later parts

Licences as stated on each project's model/dataset card at the time of use; only our measurements and small derived results are published here, not the data or weights.

- **DeepSeek-V4.1-Flash-1214** (deepseek-ai) - MIT licence. Part 2 analysed a sample of its routed-expert weights.
- **Qwen2.5-0.5B-Instruct and Qwen2.5-14B-Instruct** (Qwen team) - Apache-2.0 (Parts 4, 7). Qwen2.5-1.5B (Part 6b).
- **TinyStories** (Eldan and Li, 2023) - CDLA-Sharing-1.0 (Parts 3, 5, 6).
- **HumanEval** (OpenAI) - MIT; **MBPP** (Google) - CC BY 4.0; **WikiText-103** (Salesforce) - CC BY-SA; **UltraChat** (Tsinghua) - MIT (Parts 4, 7; Part 7 uses MBPP train/validation/prompt/test, HumanEval, UltraChat, WikiText-103).
- **Qwen4-35B-A3B** (Qwen team) - see its model card for the licence (Parts 11c, 15, 20, 21). **ExLlamaV3** (turboderp) - MIT; our Part 20 format uses its trellis code. **llama.cpp** - MIT. **EvalPlus / HumanEval+** - see <https://github.com/evalplus/evalplus>. **Rosetta Code** and **MBXP** - only token counts are published here (Part 21).
- Methods we build on are cited in each part's README (e.g. BitNet b1.58, edge-popup supermasks, MobileLLM, D2-MoE/MoBE/Sub-MoE, QTIP/EXL3, speculative decoding, "No Bubbles" megakernels).
- **logos_flux** ([Voltage Labs](https://voltagelabs.net/lab-reports/gb10-memory-and-setup/)): an independent run of our tensor-core and memory benchmarks on a third GB10, shared with permission.
