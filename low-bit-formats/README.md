# Part 15, pilot, draft: better ~1-2.5-bit formats for MoE experts (scout + pilots on Qwen4-35B-A3B)

**Status: pilot / draft.** One afternoon (30 Dec 2026) on one GB10 Spark. One calibration set, one run per build, no seeds. Everything is measured unless marked *quoted*. HumanEval differences of 3-5 problems out of 164 are within the noise we see between near-identical builds (Part 11c).

## Answer first

1. **Trellis codes are the better format, and one already exists that we can run: EXL3.**
   - EXL3's 2.54-bpw experts score **HumanEval 154/164, the same as the 4-bit reference**, with KL 0.166 / 0.105. The best ~2.5-bit GGUF, ISTA's GSQ-RCO, gets 0.232 / 0.150 and HumanEval 150.
   - EXL3's 2.04-bpw experts score HumanEval 150 and KL 0.275 / 0.163. They are 10% smaller than our 2.25-bpw build (KL 0.414 / 0.253, HumanEval 140).
   - EXL3 decodes at **74 tok/s** on one GB10, as fast as the llama.cpp 2-bit builds.
   - **But it is CUDA-only, it has no Metal path, and it cannot split across two Sparks.** So it is not an answer for the Mac, or for Ergo.
2. **Inside llama.cpp-style engines, trellis also wins, and the margin is biggest at the low end.**
   - At 1.75 bpw, ik_llama.cpp's trellis `IQ1_KT` beats mainline `IQ1_M` of the same size by about a quarter in KL: **0.497 vs 0.685**, code 0.287 vs 0.380, perplexity 7.55 vs 8.41, HumanEval 135 vs 127. **This matters for Part 13b (Ergo).** Plain IQ1_S (1.56 bpw) degrades clearly: HumanEval 109.
   - At ~2.1-2.5 bpw, our ik trellis builds only tie unsloth's IQ2 mixes. Trellis helps, but our allocation and calibration were simple.
3. **Shared-basis compression (KBVQ-MoE style) is not worth it here.** Qwen4's experts are near-independent, the same finding as on DeepSeek. A basis shared by all 256 experts of a layer holds only 18-25% of their weight energy, against 74-77% for each expert's own basis of the same rank.
4. **Recommendation: both.**
   - **Adopt now:** EXL3 for single-Spark CUDA serving where quality per GB matters. ISTA GSQ-RCO or unsloth GGUFs for the Mac and for llama.cpp.
   - **Build ours (Phase C):** usage-weighted per-expert bit levels on ik_llama.cpp's trellis types, plus Part 11e scale repair. It needs no new matmul kernels, because every level is an existing type with CUDA and Metal kernels.

## Phase A: what is out there

(See the tables in the next section: trellis/lattice, VQ, MoE allocation, 1-bit post-training, trained-from-scratch, and what exists for Qwen4 on Hugging Face.)


How to read this:
- "checked" means we opened the arXiv abstract page or PDF, or the repository or Hugging Face API, on 30 Dec 2026.
- Quality numbers are *quoted* from the papers, on their own models and benchmarks. They are not comparable across rows.
- "Usable" means a model stays coherent at that rate. "Collapsed" means perplexity blows up or accuracy falls to near chance.
- "GB10" means a CUDA kernel that should build for sm_121 (we built two of them, marked *built*). "Metal" means an Apple GPU kernel exists.

### A1. Trellis and lattice codes (~2 bits, some reaching 1-1.75)

| method | bpw | reported quality (*quoted*) | code / licence | GB10 / Metal kernel | decode cost | MoE | status |
|---|---|---|---|---|---|---|---|
| **QTIP** (arXiv 2406.11235, NeurIPS 2024) | 2-4 | the reference trellis code: better than QuIP#/AQLM at 2 bits | github Cornell-RelaxML/qtip, **GPL-3.0** (last push Jun 2025) | CUDA kernels (RTX 3090/4090-class in the paper; not tried on GB10); none for Metal | low: a hash code (1MAD/3INST) or a small lookup table, but needs a random Hadamard transform at every matmul | not in the original paper | checked |
| **EXL3** (exllamav3, turboderp) | 1.6-8, any fraction | QTIP-style trellis with per-tensor bit choice; no paper | github turboderp-org/exllamav3, **MIT**, v1.7.6 (pushed 29 Dec) | CUDA (we *built* it for sm_121; no Metal) | low (QTIP-style); its own engine only | yes, **Qwen4 supported**; turboderp publishes Qwen4 at 2.17, 2.65, ... 6.08 bpw | checked, **tested** |
| **ik_llama.cpp IQ1_KT / IQ2_KT / IQ3_KT / IQ4_KT** | 1.75 / 2.125 / 3.125 / 4.0 | trellis types inside a llama.cpp fork; IQ1_KT is called "1.75 bpw SOTA" in its PR (#616) | github ikawrakow/ik_llama.cpp, **MIT** | CUDA (we *built* it: needed a 1-line include fix plus explicit armv9 flags; its MMQ kernel aborts on GB10, so we used a cuBLAS build) **and Metal** (PR #475) | integer trellis, cheap; GGUF-compatible fork only (mainline cannot read these types) | yes; graph for Qwen4 (`qwen4exp`) exists | checked, **tested** |
| **Proteus** (ICML 2026, Yang et al.; cited in CurveTQ) | 2 | computed trellis code with no lookup table | **no public kernel** (CurveTQ says it re-implemented it) | none | low | not reported | arXiv page not found by search; cited only |
| **CurveTQ** (arXiv 2610.09212, 6 Oct 2026) | 2.29 (MoE) | **Qwen3.6-35B-A3B**: ppl 6.76 vs fp16 6.12; QTIP 7.10, Proteus 6.99; +2.1 to +2.5 points mean accuracy; no rotation, so the fastest decoder of the three | checkpoints said to be released; **no code link found** in the paper | RTX 3090 kernel described; nothing public found | lower than QTIP (no Hadamard) | **yes, the first trellis MoE result** | checked (PDF) |
| **CPTC** (arXiv 2611.22019, 17 Nov 2026) | 1-6 | lowest KL against QTIP codebooks at every bit width on Llama 3.1 8B and 70B (up to 27% lower) | **no public code found**; decoder is built into AWS Trainium 4 | Triton encoder; no GB10 or Metal decoder | very low: 2 multiplies plus a 64-byte table | not reported | checked (PDF) |
| **LLVQ** (Leech lattice, arXiv 2603.11021) | ~2 | beats QuIP#, QTIP and PVQ (their protocol) | via llvq-tetra | see Tetra | expensive: codebook too big for a table | not reported | checked |
| **Tetra** (arXiv 2609.35465, v3 17 Dec 2026) | 2.15 read (2.7 whole model) | Qwen3-4B/8B/14B: 4.8 / 4.2 / 2.5 MMLU points below 4-bit AWQ; 4B is +23.6 points vs llama.cpp IQ2_XXS | github pjmalandrino/llvq-tetra, **Apache-2.0** (8 stars) | CUDA (L40S); MLX path mentioned | six table loads per 24 weights; llama.cpp still decodes 34-64 tok/s faster | yes: Inkling 2 Mini (128 experts), 72 tok/s on L40S | checked; no Qwen4 build |
| **Unfolding the Leech lattice** (arXiv 2609.02652) | 2 (4.8 in VRAM) | measures the serving cost: the QTIP kernel reads 2.4x fewer bytes and runs 2.27x faster | same repo | CUDA | **high** (multi-shell decode) | no | checked |

### A2. Vector quantisation and codebooks

| method | bpw | reported quality (*quoted*) | code / licence | GB10 / Metal | decode cost | MoE | status |
|---|---|---|---|---|---|---|---|
| **AQLM** (arXiv 2401.06118, ICML 2024) + **PV-tuning** (arXiv 2405.14852) | 1-2.5 (1x16 ≈ 2; 1x8/2x8 lower) | Pareto-optimal below 3 bits in 2024; PV-tuning improves 1-2 bpw further | github Vahe1994/AQLM, **Apache-2.0** | CUDA kernels (needs large codebook in cache); no Metal | **high** at 1x16 (64K-entry codebook lookups) | no Qwen4 path | checked |
| **VPTQ** (arXiv 2409.17066) | 2 (also ~1.5) | strong 2-bit VQ with residuals | github microsoft/VPTQ, **MIT** | CUDA; no Metal | medium | no | checked |
| **KBVQ-MoE** (arXiv 2602.11184, ICLR 2026) | 2-3 | Qwen1.5-MoE-A2.7B at 3 bits ≈ FP16 average (67.99 vs 68.07) | no code link found | none | medium (shared SVD basis plus VQ) | yes | checked; **its premise tested by us below** |
| **GPTVQ / k2quant** | - | k2quant: no arXiv paper or repo found under that name | - | - | - | - | **unverified** |
| **GSQ** (ISTA; arXiv 2604.18556, NeurIPS 2026) + RCO allocation | 2-4.5, in **standard GGUF types** | closes most of the gap between scalar and QTIP at 2-3 bits; scales to Kimi-K2.5 | code public (link in the abstract) | **any llama.cpp backend: CUDA and Metal** | the same as IQ2/IQ3 | yes; **ISTA publishes Qwen4** (IQ2_S build = 2.75 bpw over the whole model, experts 2.50) | checked, **tested** |

### A3. Mixed precision across experts (allocation, not a new format)

| method | idea | reported (*quoted*) | code | status |
|---|---|---|---|---|
| **NatScale** / Contrast Calibration (arXiv 2610.20353) | calibrated per-expert sensitivity, then pick each expert's gate/up/down types under a size budget | **Qwen3.6-35B-A3B at 2.0 routed bpw: KL 0.199** (next best AlphaQ 0.205, MxMoE 0.273); at 2.5 bpw KL 0.098; at 3.0 bpw KL 0.058 | no link found | checked (PDF) |
| **ProQuant** (arXiv 2610.30779) | prune or prioritise: drop the worst experts and give their bits to others; RMSNorm fine-tune to stop routing drift | Qwen3-30B-A3B at 2.0 bits: Wiki ppl 8.94 (BF16 7.26, GPTQ 9.83, GEMQ 8.22); also tested at 1.5 and 2.5 bits | github ThrowBug/ProQuant, MIT | checked |
| **Colla-Q** (arXiv 2609.18131, EMNLP 2026) | give MORE bits to weak experts so that all experts degrade evenly (activation entropy) | Mixtral 8x7B at 2.05-2.54 bits | github mmai-laboratory/Colla_Q, MIT | checked |
| **MC-MoE** (arXiv 2410.06270, ICLR 2025) | linear-programming bit allocation plus dynamic pruning | 2.54 bits: 3.8% average accuracy loss | public | checked |
| **QMoE** (arXiv 2310.16795) | sub-1-bit (0.8) for the 1.6T SwitchTransformer, with an entropy-coded ternary format | usable on Switch-c2048 (an old, very over-parametrised model) | public | checked; not tested on modern MoE |
| Our Part 11b | usage-based allocation | Qwen3.8 at 2.25 bpw: code KL 0.113 vs 0.172 (uniform) | ours | measured |

### A4. 1-bit and ternary (post-training): mostly collapsed on modern models

| method | bpw | verdict |
|---|---|---|
| BiLLM (2402.04291), ARB-LLM (2410.03129), PB-LLM (2310.00034), STBLLM (2408.01803, <1 bit), BTC-LLM (2506.12040, sub-1-bit codebook) | ~1.0-1.1 (+ salient-weight masks) | **Collapsed or nearly so** on post-2024 models: perplexity several times FP16, reported mostly on LLaMA-1/2 and OPT. Research codes only (PyTorch, fake-quant); no GB10 or Metal inference kernels. |
| PTQ1.61 (2502.13179) | 1.61 | Better than BiLLM but still a large gap to 2-bit; no deployable kernel. |
| OneBit (2402.11295) | ~1 (QAT/distillation) | Usable but needs real training; no MoE result. |
| llama.cpp IQ1_S / IQ1_M | 1.56 / 1.75 | **Usable only with mixing** (big models, sensitive tensors at higher bits); has CUDA and Metal kernels. We test both below. |
| ik_llama.cpp IQ1_KT | 1.75 | trellis at the IQ1_M size; tested below |

### A5. Trained-from-scratch low-bit (needs pre-training, not applicable to Qwen4)

| method | verdict |
|---|---|
| BitNet b1.58 2B4T (2504.12285), BitNet a4.8 (2411.04965) | Usable, but only when trained at 1.58 bits from the start. Not a way to compress an existing model. |
| ParetoQ (2502.02631) | QAT study: a learning transition between 2 and 3 bits; ternary/2-bit QAT is Pareto-optimal for size. Needs tens of billions of training tokens. |
| Spectra / TriLMs (2407.12327, 2506.23025) | Ternary pre-training; usable at scale, but again only from scratch. |

### A6. What we found on Hugging Face for Qwen4-35B-A3B (30 Dec 2026)

- **EXL3:** turboderp, 2.17 / 2.65 / 3.17 / ... bpw (Apache-2.0); also a third-party 2.0 bpw build (Mia-AiLab, 53 GB with a BF16 table).
- **ISTA-DASLab GSQ-RCO:** IQ2_S (2.75 bpw overall) up to Q4_K_S.
- **unsloth:** UD-IQ1_S, **UD-IQ1_M (experts actually 2.23 bpw, measured from the file)**, UD-IQ2_XXS (2.47), UD-IQ2_M, UD-Q2_K_XL.
- **ik_llama.cpp:** only IQ1_KT at 32 GB and IQ2_KS at 34 GB (both BF16 embeddings, so not small); we made our own trellis builds instead.
- **No public Qwen4 build** for CurveTQ, CPTC, Tetra/LLVQ, AQLM, VPTQ or KBVQ-MoE.

## Phase B: pilots on Qwen4-35B-A3B

### What ran

- **Same tests as Parts 11c/11e**, on the family Spark (one GB10):
  - WikiText-2 perplexity: 40 × 2048 tokens.
  - KL against the 4-bit reference: the saved Part 11c reference logits. WikiText-2, 24 × 1024 tokens; held-out Python, 40 × 1024.
  - HumanEval: all 164 problems, greedy, thinking off, Part 11's sandboxed harness.
  - `llama-bench` pp512 / tg128.
  - Memory: GPU plus host, sampled during HumanEval.
  - The n-gram table is the shared IQ4_NL table, read from SSD as in 11c. For EXL3 it is turboderp's 8-bit table, memory-mapped from SSD.
- **Bits per weight** below are for the **routed experts only, measured from the files**: tensor bytes × 8 / weights. The ik_llama.cpp trellis types are taken at their nominal rates, because gguf-py cannot read them.
- **Builds:**

| build | how it was made |
|---|---|
| EXL3 2.17 and 2.65 (turboderp) | downloaded. Made from BF16 with EXL3's own calibration. The labels are whole-model averages; experts measure **2.04 and 2.54 bpw** |
| ISTA GSQ-RCO IQ2_S | downloaded. Experts **2.50 bpw** (a mix of IQ1_S...IQ3_XXS), the rest ~6.2 bpw |
| unsloth UD-IQ1_M | downloaded. **Despite the name, its experts average 2.23 bpw** (6.7% IQ1_M, the rest IQ2_XXS/XS/S) |
| ours: KT-mix / IQ2_KT / IQ1_KT | ik_llama.cpp `llama-quantize` from unsloth's **Q8_0** GGUF (so a re-quantisation), with an imatrix we computed on the Part 11 calibration text (256 × 512 tokens). Non-expert weights Q6_K, as in 11c. KT-mix = gate/up `IQ2_KT` + down `IQ3_KT` (2.46 bpw) |
| ours: IQ1_M / IQ1_S | mainline llama.cpp, the same source, imatrix and container: every expert at `IQ1_M` (1.75) or `IQ1_S` (1.56) |
| reference, unsloth UD-IQ2_XXS, ours 11c/11e | numbers from Parts 11c/11e, same tests |

- **Engines:**
  - mainline llama.cpp (the Part 11 build).
  - **ik_llama.cpp** at 9bf1721, with a one-line include-order fix for aarch64 and explicit armv9 flags. Its fast MoE matmul (MMQ) aborts on GB10. That is a known ik bug (#2484, open), so we used its cuBLAS build plus the bug's workaround `-cuda mmq-id-size=0`. **Prompt processing is therefore ~4x slower than it should be** (~530 tok/s). Decode is not affected.
  - **exllamav3** 1.7.6, built for sm_121, with llguidance pinned to 1.6.1. Our harness `scripts/exl3_eval.py` scores the same reference logits with llama.cpp's exact KL rule.

### Results (one GB10, table on SSD)

| build | engine | experts bpw (measured) | weights on disk (core) | WikiText-2 ppl | KL wiki / code | same top wiki / code | HumanEval | decode tok/s | prompt tok/s | RAM steady (GPU + host) |
|---|---|---|---|---|---|---|---|---|---|---|
| ref UD-Q4_K_XL *(11c)* | llama.cpp | ~4.9 | 25.1 GB | 6.196 | 0 / 0 | 100 / 100% | **154** | 56.7 | 2,364 | 24.5 GiB |
| **EXL3 "2.65" (turboderp)** | exllamav3 | **2.54** | 13.3 GB | **6.329**¹ | **0.166 / 0.105** | **84.4 / 93.9%** | **154** | **73.6** | 1,744² | 17.8 GiB³ |
| ISTA GSQ-RCO IQ2_S | llama.cpp | 2.50 | 13.4 GB | 6.424 | 0.232 / 0.150 | 82.2 / 92.4% | 150 | 65.0 | 1,899 | 14.6 GiB |
| unsloth UD-IQ2_XXS *(11c)* | llama.cpp | 2.47 | 12.4 GB | 6.541 | 0.263 / 0.155 | 80.6 / 91.9% | 152 | 70.8 | 2,327 | 13.6 GiB |
| ours KT-mix (IQ2_KT + IQ3_KT down) | ik_llama.cpp | 2.46 | 12.9 GB | 6.765 | 0.269 / 0.171 | 80.3 / 91.8% | 147 | 64.8 | 532⁴ | 14.4 GiB |
| ours GPTQ Q2_0 + 11e repair *(11e)* | llama.cpp | 2.25 | 11.75 GB | 6.203⁵ | 0.292 / 0.188 | 79.0 / 91.0% | 147 | 70.6 | 2,360 | 13.1 GiB |
| ours GPTQ Q2_0 *(11c)* | llama.cpp | 2.25 | 11.75 GB | 7.109 | 0.414 / 0.253 | 75.4 / 89.9% | 140 | 70.5 | 2,411 | 13.1 GiB |
| unsloth "UD-IQ1_M" | llama.cpp | 2.23 | 11.5 GB | 6.422 | 0.289 / 0.164 | 79.4 / 91.7% | 150 | 75.2 | 1,986 | 13-17 GiB⁶ |
| ours IQ2_KT | ik_llama.cpp | 2.125 | 11.6 GB | 6.995 | 0.347 / 0.216 | 78.2 / 90.8% | 138 | 64.6 | 520⁴ | 12.5 GiB |
| **EXL3 "2.17" (turboderp)** | exllamav3 | **2.04** | 11.2 GB | 6.636¹ | **0.275 / 0.163** | 80.0 / 92.2% | **150** | **73.6** | 1,635² | 15.9 GiB³ |
| **ours IQ1_KT** | ik_llama.cpp | **1.75** | 10.1 GB | 7.551 | **0.497 / 0.287** | 73.8 / 89.1% | **135** | 66.8 | 540⁴ | 11.2 GiB |
| ours IQ1_M (mainline) | llama.cpp | 1.75 | 10.0 GB | 8.410 | 0.685 / 0.380 | 69.1 / 87.2% | 127 | 69.7 | 1,118 | 11.5 GiB |
| ours IQ1_S (mainline) | llama.cpp | 1.56 | 9.2 GB | 9.396 | 0.816 / 0.457 | 66.6 / 85.7% | 109 | 72.7 | 2,344 | 11.4 GiB |

¹ EXL3 perplexity is from our own harness: llama.cpp-style 2048-token chunks, second half scored, with EXL3's tokeniser on the same text. On the KL token set its perplexity is 6.53 (2.65) and 6.91 (2.17), against the reference's 6.32 and unsloth IQ2_XXS's 6.68.
² EXL3 prompt speed is from its generator on a 512-token prompt (`exl3_eval.py bench`), not `llama-bench`.
³ EXL3 holds its 8-bit n-gram table index and buffers in host memory (3.1-4.3 GiB anonymous), so its total is 2-3 GiB higher than the GGUF builds at the same weight size.
⁴ ik_llama.cpp on GB10 runs without its fast MoE kernel (bug #2484), so prompt speed is not representative.
⁵ Part 11e notes that part of the repaired perplexity gain is a WikiText style fit.
⁶ steady 16.9 GiB includes ~5 GiB of n-gram table page cache that the other runs did not keep; the GPU part is 10.6 GiB.

Notes:
- **EXL3 KL needed care.** Our first EXL3 KL pass summed over the whole vocabulary. llama.cpp skips reference tokens with log-probability ≤ -16, and EXL3 puts large negative logits on rare tokens, so the first pass read 0.408 / 0.420. With llama.cpp's rule it is 0.275 / 0.163. The reference perplexity we rebuild from the saved logits matches llama.cpp to 4 digits (6.3225, 1.7972), so tokens and positions line up. Both numbers are in `results/exl3-*/kld.json`.
- **The ik_llama.cpp builds start from a Q8_0 file**, while EXL3, unsloth and ISTA start from BF16. They also use a plain imatrix: no Hessian-aware rounding, and no per-tensor allocation beyond KT-mix. Their quality is a floor for what trellis types can do in GGUF.
- **ik_llama.cpp's KT-mix decoded with CPU quantisation running alongside**, and thermal pauses hit the CPU jobs on and off (the guard log shows 89-93 °C peaks on the ACPI zones). Bench numbers for KT builds are ±5%.
- **No Mac numbers.** The Mac had a `llama-server` running (another job's Part 11c server) the whole afternoon, and has no cmake. We did not disturb it. EXL3 has no Metal path anyway. ik_llama.cpp's trellis types do have Metal kernels (its PR #475); this is untested here.
- **No 11e-style scale repair of a sub-2-bit build:** no time. The training run takes ~3.7 h.

### Quality against size, 1 to 5 bits (experts only, wiki KL to the 4-bit reference)

Wiki KL (lower is better) against routed-expert bits per weight. Each method family is one column. "-" means not measured.

| experts bpw | EXL3 trellis | GGUF trellis (ik `IQ*_KT`, ours, simple) | GGUF codebook mixes (unsloth / ISTA) | plain GGUF (ours) | usable? |
|---|---|---|---|---|---|
| 1.56 | - | - | - | 0.816 (IQ1_S, HE 109) | **degraded**: ppl 9.4, HumanEval 109, long rambling answers (114K tokens vs ~34K) |
| 1.75 | - | **0.497** (IQ1_KT, HE 135) | - | 0.685 (IQ1_M, HE 127) | trellis: **usable**; IQ1_M: weak |
| 2.04-2.125 | **0.275** (HE 150) | 0.347 (IQ2_KT, HE 138) | - | - | yes |
| 2.23-2.25 | - | - | 0.289 (UD-"IQ1_M", HE 150) | 0.414 → 0.292 repaired (Q2_0, HE 140 → 147) | yes |
| 2.46-2.50 | - | 0.269 (KT-mix, HE 147) | 0.263 (IQ2_XXS, HE 152), 0.232 (ISTA, HE 150) | - | yes |
| 2.54 | **0.166** (HE 154) | - | - | - | **≈ 4-bit on HumanEval** |
| ~4.9 | - | - | 0 (reference, HE 154) | - | - |

Below 1.56 bpw we have no runnable format. llama.cpp's smallest per-tensor types are IQ1_S (1.56) and ik_llama.cpp's IQ1_S_R4 (1.5). Going lower needs per-expert pruning or a sub-1.5-bit code (Phase C).

### Shared-basis check (KBVQ-MoE premise)

Weight-only, on layers 5, 20 and 35 of Qwen4 (Q8_0, dequantised), `scripts/shared_basis_test.py`:

| rank r | basis shared by all 256 experts | each expert's own basis | random subspace (chance) |
|---|---|---|---|
| 16 | 1.5-2.6% of energy | 8.8-11.9% | 0.8% |
| 64 | 5.2-8.5% | 28.1-32.4% | 3.1% |
| 256 | 17.8-25.2% | 74.4-76.7% | 12.5% |

- Mean |cosine| between whole experts is 0.0008-0.0043, against a chance level of 0.0008.
- A shared basis does capture more than chance, so there is some common structure. But at the same rank it captures 3-4x less than each expert's own basis. The residual would still need nearly full-rate coding.
- Same conclusion as on DeepSeek: **routed experts are close to independent, so cross-expert sharing buys little.**

## Phase C: a MrSparky format (design only, not built)

### What the evidence says we should combine

1. **The code (how each block of weights is stored).** At the same size, trellis codes beat the grid-plus-scale formats.
   - EXL3 at 2.04 bpw beats our `Q2_0` at 2.25 bpw by a wide margin (Phase B).
   - Our own Part 3f found the same on tiny models: learned and joint codes beat lattices and grids.
   - For llama.cpp we only need a code that decodes cheaply on both GB10 and Metal. ik_llama.cpp's integer trellis (`IQ*_KT`) already has CUDA and Metal kernels, and it is MIT-licensed. CPTC (a 64-byte table plus two multiplies) is the cheapest published decoder, but no code is public.
2. **The allocation (which expert gets how many bits).**
   - Part 11b: usage-based mixed precision cut code KL by 34% at the same size.
   - NatScale (*quoted*): calibrated per-expert allocation on Qwen3.6-35B-A3B reaches KL 0.199 at 2.0 routed bpw.
   - unsloth and ISTA mostly win today because of per-tensor allocation (Phase B).
3. **Repair after quantisation.** Part 11e: retraining only the scales against a 4-bit teacher cut KL by ~30% at zero size or speed cost.
4. **Not worth doing: a basis shared across experts.** Qwen4's experts are near-independent: a basis shared by all 256 experts holds 18-25% of their energy, against 74-77% for each expert's own basis. This matches DeepSeek, so we drop KBVQ-style sharing.

### The format ("MSQ": MrSparky split quant)

- **Per-expert bit levels, not per-tensor.** Every routed expert of a layer gets one of a few levels:
  - 0 bits: pruned. Its router logit is masked, and its traffic goes to the next expert (ProQuant-style).
  - ~1.6-1.75 bits: trellis (`IQ1_KT`-class).
  - ~2.1 bits: `IQ2_KT`.
  - ~3.1 bits: `IQ3_KT`.
  - 4 bits.
  The choice comes from Part 11b's usage counts times a measured sensitivity (each expert's output-KL slope), solved as a knapsack under a byte budget. Down projections get one level more than gate/up, as unsloth, ISTA and our KT-mix do.
- **Storage trick: no new matmul kernel.** Inside each layer, experts are re-sorted into one tensor per level (`ffn_up_exps.l2`, `.l3`, ...), plus a 256-entry map from expert id to (level, slot).
  - The graph runs one `MUL_MAT_ID` per level, using only the routed ids that fall in that level, and adds the results.
  - Every level is an existing type with existing CUDA and Metal kernels. The only new code is the graph and loader change and the id remap: a few hundred lines in llama.cpp/ik_llama.cpp, with no kernel work.
  - Cost: up to 4 kernel launches per projection instead of 1. With 40 layers × 3 projections, that is ~360 extra small launches per token. On GB10 at ~70 tok/s, about 14 ms per token, we would expect a 2-5% slowdown. CUDA graphs would hide most of it. *Estimate, not measured.*
- **Scales repaired** with Part 11e's training run against the 4-bit teacher. Codes stay frozen, and the format is unchanged.
- **Also usable for Ergo (Part 13b)** without a new engine, because it is plain GGUF types plus a graph change.

### Expected quality (estimates from our curve, not measurements)

Method:
1. Start from the best measured point at each rate (Phase B table).
2. Apply the Part 11b allocation gain. We assume about half of 11b's code-KL gain (-34%) carries over to a mix of trellis types, so -15%.
3. Apply the Part 11e repair gain: -25% KL, scaled down from -30%.
4. Combined: KL × ~0.64. These are planning numbers with ±30% uncertainty.

| target (experts bpw) | best measured today (wiki KL, HumanEval) | MSQ expected wiki KL | expected HumanEval (ref 154) | how |
|---|---|---|---|---|
| **2.5** | EXL3 0.166, 154 | **~0.11** | 153-155 | hot experts at IQ3_KT/4-bit, most at IQ2_KT, repair |
| **2.0** | EXL3 0.275, 150 (2.04 bpw) | **~0.18-0.20** (NatScale reports 0.199 at 2.0 on Qwen3.6-35B-A3B, *quoted*) | 150-153 | mostly IQ2_KT, ~15% of experts at IQ1_KT, ~10% at IQ3_KT |
| **1.5** | IQ1_S 0.816 (1.56); IQ1_KT 0.497 at 1.75 | **~0.35-0.45** | 135-145 | ~50% IQ1_KT, cold quarter at ~1.0-1.2 (needs a new sub-1.5 trellis rate), hot 10% at IQ2_KT |
| **1.25** | nothing runnable | **~0.55-0.7** | 120-135 | prune the coldest ~15-20% of experts (0 bits) plus the 1.5 recipe; Part 11b found 1.69 bpw already +50% KL with plain types, so expect a clear loss |
| **1.0** | nothing runnable | **> 0.9** (collapse risk) | < 120 | only with heavy pruning or real training (OneBit/ParetoQ-style); not recommended for a 35B model. A 1.1T model like Ergo has more redundancy and should degrade less (unmeasured) |

Speed: decode should stay at the trellis builds' **65-74 tok/s** on GB10, minus 2-5% for the extra per-level launches. With ik's MMQ fixed for GB10, prompt speed should be ~2,000 tok/s like mainline. On Metal, ik_llama.cpp's trellis kernels exist but are untested by us.

### What it would take to build

1. **Allocator (Python, ~1 day):**
   - per-expert usage from the Part 11b routing counts;
   - sensitivity: output-KL slope per expert from a few hundred calibration tokens;
   - knapsack over the level set.
2. **Quantiser (~1 day):** ik_llama.cpp `llama-quantize` already takes per-tensor types. We add a pass that splits each `*_exps` tensor into per-level tensors and writes the id map into GGUF metadata. Quantise from BF16 rather than Q8_0. Optionally use GPTQ/LDLQ-style error feedback inside the trellis, as CurveTQ and EXL3 do; that is where EXL3's lead over our ik builds most likely comes from.
3. **Graph change (ik_llama.cpp and mainline, ~2-3 days):** remap routed ids per level, one `MUL_MAT_ID` per level, sum. CUDA and Metal kernels are reused unchanged. For mainline llama.cpp we would also need the `IQ*_KT` types ported, or we use mainline's own IQ types per level (smaller gain).
4. **Repair (exists):** Part 11e's scale-only training, extended to the trellis block scales.
5. **Fix or work around ik bug #2484 on GB10**, so prompt processing runs at full speed.

**Cheaper first step (half a day, no code):** use ik_llama.cpp's existing per-tensor rules to give the hottest layers' down projections IQ3_KT and the coldest layers IQ1_KT. That is unsloth's trick applied to trellis types. Then repair. It tests the "trellis + allocation + repair" stack before any graph work.

## Files

- `scripts/exl3_eval.py`: EXL3 KL against llama.cpp `--kl-divergence-base` files (same tokens, positions and cutoff), WikiText perplexity, decode bench, and a minimal OpenAI endpoint for the HumanEval harness.
- `scripts/chain1.sh`, `kt_quant.sh`, `ml_quant.sh`: the ik_llama.cpp trellis and mainline 1-bit builds.
- `scripts/chain3.sh`, `eval.sh`: Part 11c's evaluation, adapted for ik_llama.cpp.
- `scripts/shared_basis_test.py`: the shared-basis check.
- `scripts/guard.sh`: memory, disk and other-workload kill guard, with staged thermal pauses.
- `results/`: per-build logs and summaries. No weights are committed.

Third-party: Qwen4-35B-A3B (Apache-2.0); GGUFs by unsloth and ISTA-DASLab (Apache-2.0); EXL3 quants by turboderp (Apache-2.0); exllamav3, ik_llama.cpp, llama.cpp (MIT); WikiText (CC BY-SA); HumanEval (MIT).
