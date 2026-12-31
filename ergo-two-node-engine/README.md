# Part 13c, pilot, draft: a faster engine for a 1.1T MoE (Amazon Ergo) at 1.6 bits on two GB10 nodes

**Status: pilot / draft.** Measured on 30 Dec 2026. Overview of all of Part 13 (build, full HumanEval, comparison with the original model): [`../ergo-1.6bit/`](../ergo-1.6bit/). Each result comes from one run with one seed and one prompt set. Numbers are *measured* unless marked *quoted*.

**Setup.** Ergo is quantised to 1.635 bpw (210.5 GiB: IQ1_S routed experts, Q4_K trunk; built in Part 13b) and served with llama.cpp across two GB10 boxes:
- node A runs `llama-server` and holds half the layers;
- node B runs `ggml-rpc-server` and holds the other half;
- they talk over a 200G direct link with RoCEv2 RDMA, using layer split (pipeline).

The baseline is **9.3-9.5 tok/s decode and 161-172 tok/s prefill (pp512).**

## Answer first
- **Speculative decoding with Amazon's official drafter (Amazon-FMR/Ergo-dspark, 3.24B, DSpark = DFlash + Markov head + confidence head) is the win:**
  - **HumanEval (fixed 40-problem subset): 37/40, the same score and the same 3 misses as without the drafter, at a median 15.9 tok/s vs 9.35 (+70%).**
  - On 5 fixed greedy prompts:
    - code: 16.4-17.3 tok/s;
    - maths: 13.4;
    - lists and prose: 8.5-8.9, slightly *below* baseline;
    - overall: 11.6 vs 9.3.
- **The confidence cut-off matters.** Without it, prose drops to 5.5 tok/s.
  - With `--spec-draft-p-min 0.5`, 69% of drafted tokens are accepted, against 22% without it.
  - At 0.7 the cut-off is too strict: overall 9.8.
- **Tensor parallel across the two nodes (llama.cpp `-sm tensor` over RPC) is 2.4x slower: tg128 3.94 vs 9.52, pp512 54 vs 161.**
  - Every layer needs two all-reduces, which is 128 network synchronisations per token.
  - Pipeline split crosses the link once per token.
- **Cheap tuning of the existing pipeline gave nothing measurable.** It was already on the direct link with RDMA, flash-attention and CUDA graphs.

## Results

### llama-bench (`-ngl 99 -fa 1 -r 2`)
| variant | pp512 t/s | tg128 t/s |
|---|---|---|
| Part 13b (quoted) | 172.1 | 9.64 |
| layer split `-ts 1/1` | 160.8 ± 1.4 | 9.52 ± 0.09 |
| `-sm tensor` (with the exact FFN rescale below, no amax guard) | 54.1 ± 1.7 | 3.94 ± 0.10 |

### Generation (llama-server `/completion`, greedy, up to 256 tokens; `results/*.json`)
| variant | code | code2 | math | list | prose | overall | drafts accepted |
|---|---|---|---|---|---|---|---|
| no draft | 9.30 | 9.45 | 9.35 | 9.41 | 9.23 | **9.33** | - |
| DSpark n_max 8 | 15.07 | 14.94 | 11.33 | 7.34 | 5.47 | 8.53 | 22% |
| **DSpark n_max 8, p_min 0.5** | **17.25** | **16.44** | **13.39** | 8.88 | 8.45 | **11.64** | 69% |
| DSpark n_max 8, p_min 0.7 | 14.21 | 15.84 | 11.41 | 8.14 | 7.49 | 9.82 | 76% |
| drafter on CPU (diagnostic) | 13.07 | 11.59 | 8.22 | 5.50 | 3.75 | 6.66 | 24% |

- **Running the drafter costs ~20% per step even when it drafts almost nothing.** It reads 3.4 GB of Q8 weights and runs a 262k-vocab head. That is why prose doesn't gain.
- **The output is not bit-identical to the no-draft run.** Greedy texts match for the first 50-480 characters and then split at near-ties. Verifying a 9-token batch uses different kernels and a different summation order from single-token decode. The texts stay fluent, and HumanEval is unchanged (37/40, same misses).

### HumanEval, fixed 40-problem subset (ids 0, 4, ..., 156; greedy; thinking off; max 1024 tokens)
| variant | passed | completion tokens | median decode tok/s |
|---|---|---|---|
| no draft (Part 13b, quoted) | 37/40 | 8,654 | 9.35 |
| **DSpark p_min 0.5** | **37/40** | 8,605 | **15.91** |

## Getting the drafter to run on CUDA + RPC (four fixes on top of upstream PR #34342)
PR #34342, still open, adds the Ergo layer-input hook that DSpark reads, and an FP16-overflow guard for the ReLU² down projections. On top of it, we needed:
1. **`-devd CUDA0`.** Without it, the scheduler split the 5-layer drafter across both nodes. The drafter borrows the target's embeddings and output head, and the run faulted.
2. **`--no-spec-draft-backend-sampling`.** Draft-side GPU sampling ran top-k over NaN logits.
3. **Draft flash-attention off** (a patch in `llama_context`). Ergo-dspark's K/V overflow FP16 inside FA, as in upstream issue #33616 item 3.
   - The NaN logits gave argmax = -1, and then an illegal memory access in the Markov head's `GET_ROWS`.
   - BF16 draft KV alone does not help, because FA casts K/V to F16.
4. `-ot ^output\.weight=CUDA0` keeps the target output head, which the drafter shares, on the drafter's GPU. This was a precaution.
- Debugging: `CUDA_LAUNCH_BLOCKING=1 GGML_SCHED_DEBUG=2 -v` names the faulting node. The drafter running correctly on CPU confirmed the bug was CUDA-only.

## The exact FFN rescale (enables `-sm tensor` without the overflow guard)
- The PR's per-token amax guard can't be split across devices, so upstream denies `-sm tensor` for Ergo. We replaced it with an exact rescale (`P13C_FFN_SCALE=0.25`):
  - multiply each layer's FFN input by 0.25, and the router weight by 4;
  - the routing logits are unchanged;
  - the expert, shared-expert and dense FFN outputs each pass through an RMS post-norm, so the 1/16 factor on ReLU² cancels;
  - the result is 16x more FP16 headroom.
- The idea was reported in the #33616 thread, done there as a GGUF weight edit.
- It made tensor split work correctly, but tensor split is slow here (see above).
- The patch is in `patches/`. It is env-gated and off by default.

## Not done / next
- An nsys profile of plain decode. Each GPU is ~50% busy, and ~11 GB is read per token across both nodes, far below bandwidth. So decode looks bound by latency, launches and RPC.
- Expert parallel (half the experts per node). It has the same per-layer combine traffic as tensor split, and llama.cpp would need new scheduler work.
- A dedicated TP engine with NCCL over RoCE was not tried.
- Sweeping `p_min` 0.3-0.6 and `n_max` 4-6. Each restart costs ~6 min, because 85 GB of weights stream to node B on every load.
- Memory: 2-8 GiB free per node while serving with the drafter.

## Files
- `scripts/serve.sh <base|dspark|tensor|tensor-dspark>`: starts the server variant.
- `scripts/rpc-start.sh`: starts the remote half.
- `scripts/bench.sh`: llama-bench wrapper.
- `scripts/gen_bench.py`: the 5-prompt greedy speed and text set.
- `scripts/compare.py`: greedy identity check.
- `scripts/build.sh`: CUDA sm_121 + RPC + RDMA build.
- `patches/p13c-on-top-of-pr34342.diff`: draft FA off, exact FFN rescale, and the env-gated amax/tensor-split switch.
- `results/`: raw JSONs, llama-bench logs, HumanEval summary.
- Recommended command:
  ```
  llama-server -m <ergo-1.6bpw-00001-of-00007.gguf> --rpc <nodeB>:50052 -ngl 99 -fa on -c 8192 -np 1 -ts 1/1 -lm none
    -ot '^output\.weight=CUDA0' -md Ergo-dspark-Q8_0.gguf --spec-type draft-dspark --spec-draft-ngl 99 -devd CUDA0
    --no-spec-draft-backend-sampling -ctkd bf16 -ctvd bf16 --spec-draft-n-max 8 --spec-draft-p-min 0.5 --jinja
  ```
  Run it with env `LLAMA_DFLASH_DEV=0` and the patched build.
- Drafter conversion: `convert_hf_to_gguf.py Ergo-dspark --target-model-dir <Ergo config+tokenizer only> --outtype q8_0` (35 s on CPU).
- The drafter is under the Amazon Ergo Open-Weights License, which permits research and internal use.
