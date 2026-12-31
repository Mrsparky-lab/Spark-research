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

---

# Part 11b, pilot, draft: more bits for popular experts, ~1 bit for rare ones

**Status: pilot / draft.** One night (30 Dec 2026), one GB10 (the worker Spark) for everything, one calibration set, one run per variant. Everything is measured. HumanEval differences of 2-3 problems out of 164 are within noise. Wiki-KL standard errors are ±0.008-0.011 and code-KL ±0.004-0.006.

## Question

Qwen3.8-Flash-Next has 512 routed experts per layer (top-10). Suppose the bits are moved by usage: frequently used experts get more bits and rarely used ones fewer.

1. Does that beat uniform 2-bit **at the same total size**?
2. Can it get the routed experts **below ~2 bits on average (about 1.7)** while keeping quality close to uniform 2-bit?

This follows Part 5b (DeepSeek: the top 10% of experts get 40% of hits) and Part 3f (where 1-bit sits on the quality curve).

## Expert usage (measured)

Routing was logged with Part 11's `llama-imatrix` hook. Shares are per layer, averaged over 48 layers (`part11b/results/usage_summary.json`, raw counts in `expert_counts.json`).

| text | tokens | top 10% of experts get | top 25% | bottom 50% get | never used, per layer (mean / max) |
|---|---|---|---|---|---|
| Part 11 calibration set (~half WikiText-103, ~half Python stdlib) | 131,072 | 37.9% (by layer 24-49%) | 63.0% | 14.1% | 1.9 / 12 |
| code (codeparrot-clean-valid, public GitHub Python) | 65,536 | **54.9%** (33-64%) | 79.2% | 6.9% | 1.9 / 10 |
| chat (UltraChat test_sft) | 65,024 | 39.9% (30-57%) | 66.9% | 10.9% | 4.0 / 31 |

- **The skew is stronger than DeepSeek's** (Part 5b, 40% on mixed prompts). It is strongest on code.
- **The popular experts depend on the topic.** On average, code and chat share only **6%** of their top-10% experts. Calibration and chat share 16%, and calibration and code 50% (the calibration set is half Python).
- **The rare tail is rare everywhere.** Rank experts by average share over the three texts. The bottom 25% then gets 4.0-4.6% of hits in *each* text, and the bottom 50% gets 15-19%.
- Only 17 of 24,576 experts were never used in any of the three texts.
- Ranking used for allocation: the mean of the three per-text shares. This weights code heavily, because code is one text plus half of the calibration set.

## What ran

- **Same GPTQ pipeline as Part 11 v2** (`part11b/code/gptq_mix.py`):
  - source weights are the Q8_0 GGUF;
  - activations come from the Part 11 v1 2-bit model;
  - damping is 0.3;
  - it is sequential: the down-proj Hessian comes from the quantised gate/up;
  - every 8th token is held out.
- The 2-bit experts are the Part 11 v2 Q2_0 bytes, reused unchanged.
- New formats, all existing llama.cpp block types:

| tier | gate / up | down | bpw (incl. scales) |
|---|---|---|---|
| rare | Q1_0 (sign bit, fp16 scale per 128) | Q1_0 | 1.125 |
| middle | Q2_0 (Part 11 v2) | Q2_0 | 2.25 |
| popular | Q3_K (3.44 bpw) | Q4_0 (4.5 bpw; the down rows are 640 wide, which does not fit Q3_K's 256-blocks) | 3.79 avg |

- llama.cpp stores one type per *tensor*, and all 512 experts of a layer share it. Plain tensor-type overrides therefore **cannot** mix types within a layer. A small engine patch (`part11b/code/patch_engine.py`) solves this:
  - a layer may carry up to 8 **expert groups** (`ffn_{gate,up,down}_exps_g{G}`, any type), plus two 512-entry lookup tables per group (row index, and in/out of group);
  - the router runs once;
  - each group runs `mul_mat_id` over the 10 selected slots, with the weights of slots outside the group set to 0;
  - the group outputs are summed.
- The groups ship as an **extra GGUF shard** (`--shard`, `build_shard.py`) on top of the base Q2_0 file. The base file's expert tensors are then skipped, not loaded.
- **Patch checks:**
  - Uniform v2 loaded through the group path (1 group) reproduces Part 11 v2 *exactly*: ppl 3.8909, KL 0.414670.
  - The same experts split into **3 random groups** in all 48 layers (`u2v2-rand3`) give ppl 3.8929 and KL 0.4157. The group path's own rounding noise is therefore about 0.002 ppl and 0.001 KL.
- Evaluation was identical to Part 11 (`eval_one.sh`):
  - WikiText-2 test ppl, 40 × 2048 tokens;
  - KL vs the UD-Q4_K_XL reference, 24 × 1024 wiki tokens and 40 × 1024 code tokens (the same base logits files);
  - HumanEval 164, greedy, thinking off, sandboxed;
  - `llama-bench` pp512/tg128.
- All runs were on the worker Spark, one GPU job at a time.

## Results

"Expert bpw" and "expert GB" cover the routed experts only. Everything else is Part 11's ISTA Q2_0 file unchanged: 3.65 GB of non-expert weights, plus the 28.8 GB n-gram table read lazily from SSD. "Resident" is the drop in MemAvailable with `llama-server` loaded (8K context).

| variant (worker Spark) | expert bpw | expert GB | resident | WikiText-2 ppl | KL wiki / code | same top token | HumanEval | decode / prompt tok/s |
|---|---|---|---|---|---|---|---|---|
| ref UD-Q4_K_XL (Part 11) | 5.10 | n/a | ~82 GB | 3.300 | 0 / 0 | 100% | 157 | 29.3 / 1,134 (Part 11, other Spark) |
| unsloth UD-IQ2_XS (Part 11) | 2.80 | n/a | ~48 GB | 3.304 | 0.171 / 0.064 | 87.7% | 154 | 34.2 / 1,135 (Part 11) |
| **uniform 2-bit, Part 11 v2 (Q2_0)** | 2.25 | 33.97 | 38.2 GB | 3.891 | 0.415 / 0.172 | 80.2% | 151 | 42.8 / 1,255 |
| same, native path (no groups, ISTA bytes) | 2.25 | 33.97 | n/a | n/a | n/a | n/a | n/a | 43.6 / 1,301 |
| **A: same size.** Rarest 25% at 1 bit, top 18% at 3/4 bits, rest 2 bits | **2.246** | 33.91 | 38.5 GB | 3.901 | **0.406 / 0.113** | 80.7% | **153** | 34.3 / 889 |
| A-random (control): same mix, experts chosen **at random** | 2.246 | 33.91 | 38.4 GB | 4.401 | 0.565 / 0.246 | 76.1% | 148 | not run |
| A0: rarest 25% at 1 bit, rest 2 bits | 1.969 | 29.73 | 34.3 GB | 4.022 | 0.468 / 0.174 | 79.1% | 151 | 39.9 / 1,036 |
| B3: rarest 55% at 1 bit, top 5% at 3/4 bits | 1.709 | 25.80 | 29.3 GB | 4.794 | 0.658 / 0.180 | 74.2% | 147 | 35.5 / 893 |
| B: rarest 50% at 1 bit, rest 2 bits | 1.688 | 25.48 | 29.2 GB | 4.622 | 0.621 / 0.202 | 75.3% | 151 | 40.4 / 1,057 |

Relative output error of the experts on held-out calibration tokens (GPTQ, mean over 48 layers): **Q1_0 0.48** (rarest 55%; range by layer 0.24-0.57), **Q2_0 0.16** (Part 11 v2, all experts), **Q3_K/Q4_0 0.016** (top 20%).

### Speed note

- The group path runs **one full `mul_mat_id` per group**, including the masked slots. A layer with 3 groups therefore does ~3× the expert matmul launches. That is why A (3 groups) decodes at 34 tok/s and B (2 groups) at 40, against 43-44 for 1 group or native.
- This is overhead of the prototype, not of the idea. A real kernel would read each selected expert once, in its own type. A would then read about the same bytes as uniform 2-bit, and B about 25% fewer. **That faster kernel was not built or measured.**

## What this means (honest verdict)

1. **At equal size, usage-based mixed precision beats uniform 2-bit, mainly on code.** Variant A has the same 33.9 GB of experts:
   - code KL **0.113 vs 0.172 (−34%)**, well outside the noise;
   - wiki KL 0.406 vs 0.415 (−2%, about 1 s.e.);
   - same-top-token 80.7% vs 80.2%;
   - HumanEval 153 vs 151 (noise);
   - WikiText ppl 3.90 vs 3.89 (equal).

   The gain lands where the upgraded experts work: the ranking is code-heavy (see usage), and the top 18% carry ~60% of code hits but ~37% of chat hits. Even so, it **does not reach** unsloth's IQ2_XS (KL 0.171 / 0.064 at 2.8 bpw). The better 2-bit *format* still matters more than smarter allocation of a weak one.
2. **Usage is what makes it work.** The same bit mix with experts chosen at random (A-random) is clearly *worse* than uniform: KL 0.565 / 0.246, ppl 4.40, HumanEval 148. Putting rare experts at 1 bit is only safe because they are rare. Putting popular ones at 1 bit is very costly.
3. **Below 2 bits it does not hold quality.** A plain sign-bit 1-bit format is too crude even for rarely used experts.
   - A0 (1.97 bpw, only the rarest 25% at 1 bit, ~4% of routed hits): wiki KL +13% (0.468) and ppl +0.13. Code KL is unchanged.
   - B (1.69 bpw): wiki KL **+50%** (0.621) and ppl 4.62 (+19%). Code KL is +17%.
   - B3 (1.71 bpw, with a small 3/4-bit top tier): better on code (0.180) but worse on wiki (0.658), and HumanEval 147.
   - B's HumanEval holding at 151 shows only that greedy HumanEval is forgiving (as in Part 11), not that quality held.
   - **Answer to question 2: no.** Not at ~1.7 bpw with Q1_0. The smallest working step was ~1.97 bpw, and even that is a visible loss on general text.
4. Why 1 bit hurts more than the hit share suggests: Q1_0 has ~3× the output error of Q2_0 (0.48 vs 0.16). The bottom 50% still carry 15-19% of all routed hits, and with 10 experts per token, almost every token passes through several of them.
5. **What might change the answer (not tested):**
   - a better ~1-bit format for the tail, such as a learned codebook or vector quantisation as in Part 3f, instead of sign + scale;
   - allocation by measured *sensitivity* (usage × per-expert error, or a KL-based search), not usage alone;
   - per-topic hot sets (code-hot vs chat-hot);
   - a calibration set closer to chat.

## Best mixed build kept

- Variant A's expert shard is kept on the worker. It is not committed (weights).
- To load it, use the patched llama.cpp (`part11b/code/patch_engine.py` applied to llama.cpp `836b3d2`): `-m <ISTA Q2_0 shard 1> --shard <mixA shard>`.

## Not done / to do

- A fused per-expert-type kernel (to get the speed back) was not built.
- No sensitivity-based allocation, and no codebook 1-bit tier.
- There is one calibration set, and the usage ranking comes from the same three texts that partly overlap the eval domains (code). Chat-heavy use would favour a different hot set.
- HumanEval is greedy with thinking off. Variants were not re-benched on the other Spark.

## Files (`part11b/`)

- `code/patch_engine.py`: the llama.cpp patch (expert groups, masked `mul_mat_id`, `P11B_SHARD` for `llama-bench`).
- `code/gptq_mix.py`: GPTQ into Q1_0 / Q3_K / Q4_0 with bit-exact packers. `--selftest` checks the packing against gguf-py's dequantisers.
- `code/make_plan.py`, `code/usage_stats.py`, `code/route.sh`, `code/prep_text.py`: usage measurement and ranking.
- `code/build_shard.py`, `code/test_shard.py`: write a group shard; the exactness test.
- `code/eval_one.sh`, `code/queue2.sh`, `code/queue3.sh`, `code/guard.sh`: evaluation runs.
- `results/`: per-variant logs and summaries, `usage_summary.json`, `expert_counts.json`, `eval.log`, `gptq*.log`. No weights or datasets.

Third-party: codeparrot-clean-valid (GitHub code, mixed licences, used only for measurement); UltraChat 200k (MIT); others as in Part 11.

## Part 11c: the same recipe on Qwen4-35B-A3B

See [`../qwen4-2bit/README.md`](../qwen4-2bit/README.md). Short version: with its n-gram table on SSD, a 2.25-bpw Qwen4 runs in ~13 GiB on one GB10 and decodes at 70 tok/s. The table can go to 4 bits (and almost 3) with no measurable loss, but 2 bits hurts code. Our GPTQ Q2_0 loses clearly to unsloth's UD-IQ2_XXS (KL 0.41 vs 0.26, HumanEval 140-145 vs 152).

---

# Part 11d, pilot, draft: faster engines for our ~2-bit Qwen3.8-Flash-Next on ONE Spark

**Status: pilot / draft.** One morning (30 Dec 2026), one GB10 (the worker Spark), one run per cell (HumanEval) and three samples per speed cell (medians). Everything is measured unless marked *quoted*. HumanEval differences of 2-3 problems out of 164 are within noise.

## Question

Part 11 ran everything on llama.cpp (Q2_0 43 tok/s, IQ2_XS 34, 5.25-bit reference 29). Do the GB10-tuned engines of the Strata family run **the same files** faster, with or without their draft models, and without hurting quality? And how does NVIDIA's QAD 4-bit build compare on one Spark?

## What ran

- **Builds** (no weights were changed or converted):
  - **ours v1** (Part 11 GPTQ Q2_0, 2.25-bpw experts, 37.6 GB + the shared 28.8 GB n-gram table shard);
  - **unsloth UD-IQ2_XS** (2.80-bpw experts). Its n-gram table shard has the same tensor bytes as ISTA's (SHA-256 of the 28.8 GB tensor data identical), so all builds share one table;
  - **ours mixA** (Part 11b, same size, usage-based 1/2/3-4-bit experts) on llama.cpp only: its expert groups need the Part 11b engine patch, which no other engine has.
- **Engines**, all built from source on the Spark (CUDA 13.0, sm_121):
  - **llama.cpp** `836b3d2` (Part 11 build), `-ngl 99 -lm mmap -lzm on -fa on`, 16K context. Drafter: the model's own MTP head (unsloth `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, `--spec-type draft-mtp --spec-draft-n-max 2`). The `shared-` variant of that head did not load in this build (missing `token_embd`).
  - **Strata** (Niko1221/Strata, MIT) `60ae5d1`, engine 0.1.98, with its own GB10 defaults (18 "SM121" speed switches, `--mmap-experts`, 32K prompt chunk, int8 KV, 16K context). The GGUF experts and table are read **in place**; the pack step (`iq_pack.py --compat-bf16`) only rounds 195 small Q8_0 hyper-connection projections to BF16 for the CPU side (on NVIDIA the engine reads the file's Q8_0 values by default, per its docs). Drafters: the base model's MTP layer (`mtp_fetch.py` → Q2_0 experts, `--spec 4 --mtp-q4 all --mtp-hnorm stream`) and **DFlash2** (incoai/Qwen3.8-Flash-Next-DFlash2, Apache-2.0, pinned revision, Q4_0 pack with SHA-256 matching Strata's pin; `--spec 6 --draft-conf 0.35`).
  - **strata-relic** (KyokoTanaami, MIT): its patch on Strata `7c98495` (engine 0.1.89) plus its Linux GCC fix. It targets Qwen4 on a 12 GB card, but it is a Strata fork, so the default Qwen3.8-Flash-Next path builds and runs. Its Windows-only parts (n-gram heads in RAM, ranked host memory) do nothing on Linux.
  - **PolyStrata** (simplexai-labs, MIT) `3a85be5`: on GB10 only its copy of the Strata engine (0.1.66) is supported; the strata-poly engine is not, per its own docs.
  - **vLLM** (community container `eugr/spark-vllm-b12x`, the one named on NVIDIA's model card) for `nvidia/Qwen3.8-Flash-Next-FP4-Local` (revision `3c1a551`).
- **Same client for every engine** (`part11d/code/speed.py`, OpenAI chat API, streaming, greedy, thinking off): decode tok/s on a 512-token code answer and a 512-token chat answer (median of 3, after a warm-up), prefill tok/s on ~3.5K-token WikiText prompts with a fresh prefix each time (median of 3), and 8 fixed prompts (4 code, 4 chat, 128 tokens) for greedy agreement. HumanEval 164: the Part 11 harness (`humaneval_run.py`, greedy, thinking off, sandboxed tests).
- **Memory** is "in use at peak" = idle free memory (~117 GB on this Spark) minus the lowest MemAvailable during the run (1 s samples). It includes the KV cache and Strata's conversation cache.
- Guards: one GPU job at a time; every job was stopped if free memory fell below 30 GB. GPU peaked at 82 C; no thermal zone passed 90 C.

## Results

Decode is tok/s for one stream. "Same as llama.cpp" counts identical 128-token greedy answers out of 8 against **llama.cpp without a drafter on the same file**, with the mean share of the reference answer that matches word for word before the first difference.

| engine | build (expert bpw) | drafter | memory at peak | decode code / chat | prefill (3.5K) | draft acceptance | HumanEval | same as llama.cpp |
|---|---|---|---|---|---|---|---|---|
| llama.cpp | ours v1 Q2_0 (2.25) | none | 38 GB | 41.4 / 41.3 | 1,132 | n/a | 154 (Part 11) | reference |
| llama.cpp | ours v1 | MTP | 39 GB | 69.1 / 57.5 | 1,045 | n/a | not run | 4/8, 65% |
| Strata 0.1.98 | ours v1 | none | 70 GB | 47.9 / 45.6 | 2,022 | n/a | not run | 4/8, 62% |
| **Strata 0.1.98** | **ours v1** | **MTP** | 71 GB | **89.1 / 75.0** (repeats: 103.7 / 69.0, 103.3 / 68.9) | **2,040** | 0.87 | **154/164** | 4/8, 62% |
| Strata 0.1.98 | ours v1 | DFlash2 | 71 GB | 104.0 / 69.4 (repeat 103.1 / 68.5) | 2,007 | 0.59 | 154/164 | 4/8, 62% |
| strata-relic (0.1.89) | ours v1 | MTP | 68 GB | 102.7 / 73.5 | 2,031 | 0.84 | 153/164 | 4/8, 72% |
| PolyStrata (0.1.66) | ours v1 | MTP | 64 GB | 96.9 / 64.6 | 1,827 | 0.84 | 152/164 | 3/8, 66% |
| llama.cpp | ours mixA (2.25, Part 11b) | none | ~35 GB | 32.3 / 33.0 | 772 | n/a | 153 (Part 11b) | different weights |
| llama.cpp | unsloth IQ2_XS (2.80) | none | 45 GB | 33.4 / 33.4 | 1,006 | n/a | 154 (Part 11) | reference |
| llama.cpp | unsloth IQ2_XS | MTP | 49 GB | 57.5 / 50.1 | 946 | n/a | not run | 4/8, 66% |
| **Strata 0.1.98** | **unsloth IQ2_XS** | **MTP** | 80 GB | **94.1 / 63.9** | 1,898 | 0.86 | **156/164** | 2/8, 52% |
| Strata 0.1.98 | unsloth IQ2_XS | DFlash2 | 78 GB | 93.7 / 63.4 | 1,892 | n/a | not run | 2/8, 52% |
| vLLM (b12x) | NVIDIA FP4-Local (QAD NVFP4, ~4.5) | none / MTP | **did not fit our 30 GB free-memory rule** | n/a | n/a | n/a | n/a | n/a |

Raw numbers: `part11d/results/` (`summary.json`, per-run `speed.json`, `agree.jsonl`, `he_summary.json`, `agree_vs_*.json`, `eval.log`).

Notes:

- **Exactness inside Strata.** On our v1 file, Strata's answers were **identical (8/8) with no drafter, MTP and DFlash2**, and the MTP and DFlash2 HumanEval runs produced the same 154 passes from the same completions. Its drafters change speed only. llama.cpp's MTP path is *not* bit-exact against its own no-draft path (4/8 identical): batched verification changes the arithmetic.
- **Engine vs engine.** Strata and llama.cpp agree on 4 of 8 answers, and where they differ they split late (on average after ~60% of the reference answer). The two engines round differently (Strata's own fused kernels and FP4-activation prompt path, which its docs say move the first-token distribution a little: mean KL 0.02-0.03 *quoted*). HumanEval does not move (154 vs 154 on v1).
- **Speed run-to-run.** The first Strata+MTP run measured 89 tok/s on code; three later runs of the same engine, file and drafter (two with the conversation cache off) measured 103-104. The first run was the first start after a fresh page cache [inferred]. Chat varied 69-75. Treat Strata+MTP on our v1 as **~90-104 code / ~69-75 chat**.
- **MTP vs DFlash2.** On this Spark they tie on speed (code 103-104, chat 69). DFlash2's per-token acceptance is lower (0.59 vs 0.87) but it proposes wider windows. Strata's own GB10 page reports DFlash2 slower (37 vs 45 tok/s, IQ3_S, *quoted*); we did not see that here.
- **Memory.** Strata uses ~30 GB more than llama.cpp on the same file (71 vs 38 GB on v1; 80 vs 45 on IQ2_XS). Its log shows a 31.6 GiB GPU expert cache holding all 24,576 experts *in addition to* the mapped expert file, so the experts are effectively held twice [inferred from the log; its docs say `--mmap-experts` keeps one copy]. It still fits one Spark with room to spare.
- **Prefill** is ~1.8× faster on the Strata engines (1,830-2,040 vs 1,000-1,130 tok/s at 3.5K tokens).
- **mixA** runs only on our patched llama.cpp, whose prototype group path costs speed (Part 11b); 32 tok/s here vs 34 in Part 11b.

### NVIDIA Qwen3.8-Flash-Next-FP4-Local (QAD NVFP4): not run

- **Licence:** NVIDIA Open Model Agreement (commercial and non-commercial use allowed), with the Qwen Community License 1.0 for the base model. **Size:** 102.3 GB of files (64.4 GB experts, 28.9 GB n-gram table, 7.0 GB other, 1.6 GB MTP).
- The card says it runs on one DGX Spark in vLLM. In the named container the weights loaded (71.4 GB in ~114 s), but right after loading, free memory fell to **4-28 GB** for a few seconds in **all 6 starts** (memory share 0.68 and 0.62, context 32K → 16K, prefill batch 4096 → 1024, eager mode, fixed 4 GB KV cache). Our guard stops any job below 30 GB free, so **no speed or quality number was taken**. The table was set to stay on SSD (`VLLM_PLE_TABLE_MEMORY=disk`; the container reads it).
- We do not know whether it would have come up with the guard relaxed. That would be a separate, supervised try. The files were deleted afterwards (re-downloadable).

## What this means (honest verdict)

1. **Engine choice matters more than anything Parts 11-11b did to the weights.** The same 2.25-bpw file runs **~2.5× faster** on Strata with a drafter (89-104 tok/s code, 69-75 chat) than on llama.cpp without one (41), and ~1.5× faster than llama.cpp with its MTP drafter (69 / 58). Prefill is ~1.8× faster. HumanEval is unchanged (154/164).
2. **Most of the gain is the drafter, verified exactly.** Without a drafter Strata is only ~15% faster than llama.cpp (48 vs 41). Its MTP drafter (acceptance 0.87) and its exact verification do the rest, and on code the drafts land especially well.
3. **Strata, strata-relic and PolyStrata are one engine family and perform alike on GB10.** relic (102.7 / 73.5, HE 153) is level with upstream Strata; PolyStrata ships an older copy (0.1.66) and is ~6-10% slower (96.9 / 64.6, HE 152). relic's Qwen4-specific work (SSD n-gram heads, Universal DFlash2) is aimed at Part 11c's Qwen4, not this model; note it for 11c.
4. **Better quality at nearly the same speed: unsloth IQ2_XS on Strata.** 94 tok/s code / 64 chat, HumanEval **156/164** (our best 2-bit score so far; Part 11 measured lower KL for it too), at ~80 GB peak memory.
5. **NVIDIA's QAD 4-bit build is still untested here**: it did not start within our free-memory rule on one Spark.

**Fastest good setup for one Spark (measured):** Strata (0.1.98, built from source) + the MTP drafter on **our v1 Q2_0** build: ~90-104 tok/s code, ~69-75 chat, ~2,000 tok/s prefill, HumanEval 154/164, ~71 GB. If quality matters more than ~10% speed and 9 GB of memory: the same engine on **unsloth UD-IQ2_XS** (94 / 64 tok/s, 156/164, ~80 GB).

**Addendum (30 Dec 2026, pilot, private task set):** on 17 private real-app coding tasks (Swift/Kotlin/web/Rust, compile-and-test graded, one fix-it retry), Strata + MTP on one Spark, thinking low: our v1 Q2_0 **3/17 first try, 9/17 after retry** (~94 tok/s); unsloth IQ2_XS **7 → 16/17** (~74 tok/s); NVIDIA NVFP4 (~4.5 bpw, HumanEval 158/164) **9 → 15/17** (~52 tok/s, clocks thermally reduced). Thinking off: v1 1 → 1, NVFP4 5 → 6. A 2.9-bpw DeepSeek-V4.1-Flash build on two Sparks (thinking low) scored 16 → 17 on the same tasks. HumanEval (154-158) hides most of this gap. Tasks and outputs are not published.

## Not done / to do

- NVIDIA FP4-Local speed and quality (needs a supervised start with the memory guard relaxed, or a lower-memory loader).
- HumanEval was not run for llama.cpp+MTP (it is exact in intent; our agreement check shows it is not bit-exact) or for Strata without a drafter (same answers as with MTP on 8/8 prompts).
- One run per HumanEval cell; three speed samples per cell; one prompt length for prefill (~3.5K); 16K context only; single stream only.
- mixA on a faster engine needs a per-expert-type kernel in that engine (Part 11b's to-do).
- Strata's double-held experts (~30 GB) were not investigated.

## Files (`part11d/`)

- `code/speed.py`: one OpenAI-API client for decode, prefill and the 8 agreement prompts. `code/agree.py`, `code/collect.py`: agreement and summary tables.
- `code/run_llama.sh`, `code/run_strata.sh`, `code/run_vllm.sh`: one run per engine (server start, speed, optional HumanEval). `code/q*.sh`: the queues as run. `code/guard.sh`, `code/memsamp.sh`, `code/build_*.sh`, `code/prep_strata.sh`.
- `results/`: per-run `speed.json`, `agree.jsonl`, `he_summary.json`, engine start lines, the vLLM log tails, `eval.log`, `guard.log`. No weights.

Third-party: Strata, strata-relic and PolyStrata (MIT); llama.cpp (MIT); vLLM (Apache-2.0); incoai Qwen3.8-Flash-Next-DFlash2 (Apache-2.0); unsloth MTP head and IQ2_XS GGUF; NVIDIA Qwen3.8-Flash-Next-FP4-Local (NVIDIA Open Model Agreement); others as in Part 11.
