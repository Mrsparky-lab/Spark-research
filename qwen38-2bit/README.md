# Part 11, pilot, draft: Qwen3.8-Flash-Next at ~2 bits on ONE DGX Spark

**Status: pilot / draft.** One night (29-30 Dec 2026), one GB10 for evaluation, one calibration set, one run per variant. Everything is measured unless marked *quoted*. HumanEval differences of 2-3 problems out of 164 are within noise.

## Question

Can a ~2-bit post-training build of Qwen3.8-Flash-Next run on **one** Spark with quality close to a ~4-bit build? And does GPTQ-style calibration (Parts 3c and 3e) beat the best public 2-bit builds?

## Model facts (checked 29 Dec 2026)

- Licence: **Qwen Community License 1.0** (permissive, MIT-style text), **not** Apache-2.0. The ISTA GGUF repo is tagged apache-2.0, but the base weights keep the Qwen licence.
- 125B transformer parameters, of which 120.8B are routed experts. There are 512 experts per layer (top-10 plus 1 shared), 48 layers in a 3:1 DeltaNet : sparse-attention pattern, and hidden size 2560.
- **Plus a 51.2B n-gram embedding table** (a lookup table, read one row per token) and a 4B MTP head. The "180B" safetensors total includes the table.
- In llama.cpp the n-gram table is a separate 28.8 GB shard at IQ4_NL (4.5 bpw). With `-lm mmap -lzm on` it is read lazily from SSD and does not have to stay in memory. Every build below shares that same shard.

## What ran

- Engine: llama.cpp `836b3d2` (29 Dec 2026), CUDA 13, built for sm_121. Flags: `-ngl 99 -lm mmap -lzm on -fa on`.
- The 4.05-bpw EXL3 build we used before was **not evaluated**. The two-Spark engine that ran it has been retired, and this part is about one Spark. In its place, the **reference is unsloth UD-Q4_K_XL**: 5.25 bpw on the non-table weights, 5.10 bpw on the experts.
- Variants:

| variant | expert format (bpw) | dense layers (bpw) | how made |
|---|---|---|---|
| ref: unsloth UD-Q4_K_XL | Q4_K/Q5_1/Q8_0 (5.10) | 8.90 | public, imatrix |
| unsloth UD-IQ2_XS | IQ2_S/IQ2_XXS/IQ4_NL/Q2_0 mix (2.80) | 7.66 | public, imatrix |
| ISTA GSQ-RCO Q2_0 | Q2_0 (2.25) | 5.88 | public, GSQ (learned grid assignment) + RCO allocation |
| **ours v1: GPTQ Q2_0** | Q2_0 (2.25) | 5.88, identical bytes to ISTA | GPTQ calibrated on activations from the 4-bit ref |
| **ours v2: GPTQ Q2_0, sequential** | Q2_0 (2.25) | same | as v1, but activations re-captured from our own v1 2-bit model |
| ours: plain rounding (RTN) | Q2_0 (2.25) | same | importance-weighted scale search, no error feedback |

- Our builds start from ISTA's file and overwrite only the 144 routed-expert tensors in place (same type, same bytes). The comparison against ISTA is therefore **experts-only**.
- Q2_0 in llama.cpp is 64 weights per block, one fp16 scale, values {-1, 0, +1, +2} × d. The symmetric {±0.5, ±1.5} grid from Part 3e has **no llama.cpp kernel**. It was only compared on per-layer error (see below).
- GPTQ details:
  - Source weights are the unsloth Q8_0 GGUF.
  - Damping is 0.3 × mean diag(H), chosen on held-out tokens of layer 20 (0.01: 0.226, 0.1: 0.197, 0.3: 0.189 expert-output error).
  - Blocks of 128 columns. Per group of 64, the scale is searched over 24 magnitudes × 2 signs, scored by diag(H) importance.
  - gate/up use the expert's input Hessian. down uses the Hessian of the *quantised* gate/up output.
  - Every 8th calibration token per expert is held out for error statistics.
- Calibration: 256 × 512 tokens (131,072). Half is WikiText-103 *train*, half is Python standard-library source. Activations were captured by a small patch to `llama-imatrix` (`imatrix_dump_patch.py`). Quantising one layer takes ~2 min on one GB10, ~95 min for all 48.
- Evaluation, all on one GB10:
  - WikiText-2 *test* perplexity: 40 × 2048 tokens.
  - KL divergence against the reference: WikiText-2, 24 × 1024 tokens.
  - Code KL: 40 × 1024 tokens of Python files from a different package set than the calibration.
  - HumanEval: all 164 problems, greedy, thinking off, chat template, tests run in a network-less sandbox.
  - `llama-bench`: pp512 / tg128.
- Vendor reference: the hosted Qwen3.8-Flash API (the production model built on this one, so not necessarily identical weights) on the same HumanEval prompts.

## Results

| variant | total files (resident without the table) | fits one Spark? | WikiText-2 ppl | KL vs ref (wiki / code) | same top token vs ref | HumanEval pass@1 | decode tok/s | prompt tok/s |
|---|---|---|---|---|---|---|---|---|
| vendor API (hosted) | n/a | n/a | n/a | n/a | n/a | 157/164 (95.7%) | n/a | n/a |
| ref UD-Q4_K_XL | 111.3 GB (82.5) | **yes**, ~82 GB used | 3.300 | 0 / 0 | 100% | **157/164 (95.7%)** | 29.3 | 1,134 |
| unsloth UD-IQ2_XS | 75.8 GB (47.0) | yes, ~48 GB | **3.304** | **0.171 / 0.064** | **87.7%** | 154/164 (93.9%) | 34.2 | 1,135 |
| ISTA GSQ Q2_0 | 66.4 GB (37.6) | yes, ~48 GB | 3.834 | 0.427 / 0.180 | 79.9% | 152/164 (92.7%) | 43.4 | 1,244 |
| ours v1 GPTQ Q2_0 | 66.4 GB (37.6) | yes | 3.930 | 0.413 / 0.167 | 80.3% | 154/164 (93.9%) | 43.7 | 1,266 |
| ours v2 GPTQ Q2_0 (sequential) | 66.4 GB (37.6) | yes | 3.891 | 0.415 / 0.172 | 80.2% | 151/164 (92.1%) | ~43.4 (same format) | ~1,250 |
| ours RTN Q2_0 | 66.4 GB (37.6) | yes | 3.959 | 0.461 / 0.172 | 78.7% | not run | 43.3 | 1,242 |

Notes:

- **Memory** is the drop in MemAvailable with `llama-server` loaded (8K context, table lazy).
- **Speeds** are from back-to-back `llama-bench` runs with nothing else on the GPU (`results/bench_clean.txt`). The two bench runs taken during the v1/v2 evals overlapped a small training job on the same GPU and are discarded (`bench-CONTENDED-discard.json`). The v2 file has the same format and byte count as v1, so its speed is assumed equal (not separately re-measured).
- **Perplexity** standard errors are ±0.03-0.04. **KL** standard errors are ±0.004-0.008.

### Per-layer error: GPTQ does what it should, layer by layer

Held-out tokens, relative output error of the routed experts (gate→up→down), averaged over 48 layers (`results/gptq_v*_layer_stats.json`):

| expert weights | gate | up | down | expert output |
|---|---|---|---|---|
| plain rounding (ours) | 0.072 | 0.103 | 0.116 | 0.264 |
| ISTA GSQ | 0.068 | 0.099 | 0.133 | 0.233 |
| ours GPTQ v1 | 0.035 | 0.051 | 0.094 | **0.166** |
| ours GPTQ v2 | 0.033 | 0.048 | 0.092 | **0.160** |

- Ours has lower error than GSQ in **all 48 layers**.
- On layer 20 (held-out tokens, damping 0.1), the symmetric {±0.5, ±1.5} grid lowered GPTQ gate/up error by a further ~7%: gate 0.0479 → 0.0444, up 0.062 → 0.057. It could not be tested end to end.

### Expert coverage in calibration

- 131,072 tokens × 10 routes give a median of ~1,640 tokens per expert per layer. That is fewer than the 2,560 input dimensions, so the Hessians are rank-limited. This is why heavy damping (0.3) won.
- Experts with **0** calibration tokens: 82 of 24,576 in v1, 92 in v2, at most 10-12 in any layer. Experts with fewer than 16 tokens: 271 (v1) and 285 (v2). Experts with fewer than 64 tokens: 694 (v1) and 777 (v2).
- Zero-token experts fell back to plain MSE rounding. Rare experts are where a smaller calibration set hurts most. Part 11b looks at giving them fewer bits.

## What this means (honest verdict)

1. **The 4-bit-class build already runs on ONE Spark.** With llama.cpp and the n-gram table read lazily from SSD, the 5.25-bpw reference needs ~82 GB and decodes at 29 tok/s on one GB10. Our earlier two-Spark setup was an engine choice (tensor-parallel EXL3), not a memory necessity. The trade-off is speed: 29 tok/s on one Spark, against roughly 90-110 at TP=2 with MTP on the old engine (*quoted from our earlier notes, different engine*).
2. **The best "2-bit" option is not really 2 bits.** unsloth UD-IQ2_XS averages ~2.8 bpw on the experts and 3.0 overall. It is about equal to the reference on WikiText perplexity (3.304 vs 3.300) and has the lowest KL by far (0.17 wiki, 0.06 code). It loses 3 HumanEval problems, uses ~48 GB and is 17% faster than the reference. **This is the one to use if memory matters.**
3. **True 2.25-bpw experts (Q2_0) cost real quality.** Perplexity rises 16-19%, KL is 0.41-0.43, and the top token matches the reference only 80% of the time. HumanEval still holds at 151-154/164, but greedy HumanEval is forgiving. In exchange they are the fastest (43 tok/s, +48% over the reference) and need ~38 GB plus the table.
4. **GPTQ vs the best public Q2_0 (ISTA GSQ): a tie, not a win.**
   - 30% lower per-layer error turned into only slightly lower KL (0.413-0.415 vs 0.427 wiki, 0.167-0.172 vs 0.180 code) and slightly *worse* WikiText perplexity (3.89-3.93 vs 3.83).
   - Re-calibrating sequentially on our own 2-bit model's activations (v2) changed almost nothing (ppl 3.93 → 3.89, KL 0.413 → 0.415, HumanEval 154 → 151, within noise).
   - Over plain rounding, GPTQ is a clear but modest gain (KL 0.461 → 0.413).
   - Likely reasons, none tested here:
     - GSQ optimises the grid assignment against the model's loss, not layer by layer.
     - Our calibration set is small for 512 experts.
     - Per-layer output error is a poor stand-in for end-to-end error at 2 bits.
   - This matches Part 3c: calibration matters, but the remaining gap at ~2 bits is set by the format and the allocation, not by the rounding algorithm.
5. For one Spark: **IQ2_XS (75.8 GB of files, ~48 GB resident) is the sensible default.** The 4-bit reference also fits if 82 GB is acceptable. Pure Q2_0 is for when speed or memory matters more than quality.

## Not done / to do

- **NVIDIA `nvidia/Qwen3.8-Flash-Next-FP4-Local` (QAD, quantisation-aware distilled FP4)**: to be tested as a further one-Spark reference in Part 11d.
- The EXL3 4.05-bpw build was not evaluated (no working one-Spark loader for it here).
- The symmetric 2-bit grid was not tested end to end, because llama.cpp has no kernel for it.
- There is one calibration set and one seed. HumanEval was run greedy with thinking off; no reasoning-mode or long-context evaluations were done.
- MTP drafting was not tested.

## Files

- `gptq_q2.py`: GPTQ / RTN into llama.cpp Q2_0 for the routed experts, with held-out error stats and optional GSQ comparison.
- `assemble.py`: in-place replacement of the expert tensors in a Q2_0 GGUF, with byte checks.
- `imatrix_dump_patch.py` and `dump_activations.sh`: capture of MoE inputs and routing ids.
- `eval_one.sh`: perplexity, KL, bench and HumanEval for one GGUF.
- `humaneval_run.py`: HumanEval against an OpenAI-compatible endpoint, with sandboxed tests.
- `results/`: raw logs and summaries. No weights are committed.

Third-party: Qwen3.8-Flash-Next (Qwen Community License 1.0); GGUFs by unsloth and IST-DASLab (GSQ/RCO); llama.cpp (MIT); WikiText (CC BY-SA); HumanEval (MIT).
