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
