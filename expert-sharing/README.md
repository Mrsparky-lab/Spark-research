# Do the routed experts share structure we could exploit below 3 bits?

**Part 2, phase 1. Draft.** This is weight-only analysis. No model was run, and no quality (perplexity or task) numbers are included.

## Question

Several recent MoE compression methods (Sub-MoE, MoBE, delta-from-mean schemes and others) assume that the routed experts in a layer are redundant: close to a common base after neuron permutation, or spanned by a shared low-rank basis. If this were true for DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1214`), sharing could be combined with low-bit quantisation to go below roughly 3 bits per weight with less error than quantisation alone. Phase 1 tests whether the redundancy exists in the released weights.

## What was analysed

- Model: `deepseek-ai/DeepSeek-V4.1-Flash-1214`. Each MoE layer has 384 routed experts plus one shared expert. Hidden size H = 5120 and expert intermediate size I = 2304. In the checkpoint, w1 (gate) and w3 (up) are [2304, 5120] and w2 (down) is [5120, 2304].
- Layers 2, 12, 22, 32 and 39: all 384 experts and the shared expert, about 34 GB downloaded by HTTP range requests (`fetch_experts.py`).
- **Format of the starting weights:** the routed experts are already FP4 (E2M1, two codes per byte with the low nibble first) with one E8M0 power-of-two scale per 1×32 block. That is **4.25 bits per weight** including scales. The shared expert is FP8 e4m3 with 32×32 E8M0 block scales. Dequantisation is exact (`dq.py`, `analyse_gpu.py`). Every "bits per weight" figure below should be read against this 4.25-bit starting point: the 2-3 bit targets are a 1.4-2.1× reduction from a model that is already quantised.

## Method

Everything runs in `analyse_gpu.py` on one GB10 GPU (PyTorch 2.14.1+cu130, fp32 maths, TF32 off). The job was memory-capped at 40 GB, checkpointed per layer and stage, and took about 12 minutes per layer. All three projections are handled as [I, H] matrices (gate, up and down transposed), so neuron *j* is row *j* of each.

1. **Naive similarity** (all 384 experts):
   - cosine similarity of each expert to the shared expert and to the leave-one-out mean of the other 383;
   - the full 384×384 pairwise cosine matrix;
   - nearest-neighbour cosine;
   - the residual ‖W − mean‖/‖W‖.
2. **Permutation-aware similarity:**
   - Hungarian matching (`scipy.optimize.linear_sum_assignment`) of the 2304 neurons, using gate, up and down jointly. It allows for the SwiGLU symmetries: neuron permutation, plus a joint sign flip of the up row and down column.
   - 48 random expert pairs per layer, plus 8 experts aligned to the shared expert.
   - A **null baseline**: the same matching applied to pairs of independent Gaussian matrices of the same shape. Any matching of 2304 objects raises cosine above zero, so only the rise *beyond* this null indicates real shared structure.
   - An aligned mean over 128 experts, from two iterations of align-to-reference.
3. **Compression curves** (32 evaluation experts per layer, relative Frobenius error vs rank):
   - (a) mean base plus truncated-SVD delta, with the mean taken over all 384 experts (unaligned), over the same 128-expert subset (unaligned) and over the 128-expert aligned subset;
   - (b) a shared basis (Sub-MoE style): eigenvectors of Σ_e W_eᵀW_e over all 384 experts, with each expert stored as coefficients in the top-k shared directions;
   - (c) independent per-expert SVD.
   - Factor storage: 16-bit is taken as exact. At 8 and 4 bits the factors are **actually quantised** (asymmetric RTN, group 128, fp16 scale and zero, i.e. b + 0.25 bits) and the error is measured, not estimated. The bf16 base matrix is amortised over 384 experts (+0.042 bits/weight).
   - A plain RTN baseline at 2/3/4 bits (group 128) on the weights and on the aligned delta.
4. **Output-space error:**
   - 8 experts × 1024 random tokens per layer, comparing the SwiGLU expert output with the reconstruction at matched storage (2.0 and 3.0 bits/weight).
   - **Input assumption:** x = `ffn_norm.weight` ⊙ z with z ~ N(0, I), i.e. an RMSNorm output with unit RMS before the gain. SwiGLU uses the model's clamp (gate ≤ 10, up in [−10, 10]); the clamp was never hit under this input. The routing weight is not applied.
   - Real activations are anisotropic, so these errors are only indicative (see *Limitations*).
5. **Literature comparison:** quoted figures, not reproduced here.

## Results

CSV files are in `results/`: `similarity.csv`, `alignment.csv`, `curves_rel_fro_err.csv` and `output_space.csv`. Full per-layer JSON files are `results/L{2,12,22,32,39}.json`.

### 1. Naive similarity: the experts are essentially orthogonal

| Layer | Proj | cos to shared | cos to mean of the other 383 | ‖W−mean‖/‖W‖ | mean pairwise \|cos\| | max pairwise \|cos\| |
|---|---|---|---|---|---|---|
| 2 | gate / up / down | 0.0008 / 0.000 / 0.000 | 0.005 / 0.000 / 0.000 | 1.001 | 0.0004 / 0.0003 / 0.0002 | 0.002 |
| 12 | gate / up / down | 0.0009 / 0.000 / 0.000 | 0.009 / 0.000 / 0.000 | 1.001 | 0.0006 / 0.0002 / 0.0003 | 0.004 |
| 22 | gate / up / down | 0.0011 / 0.000 / 0.000 | 0.021 / 0.000 / 0.000 | 1.001 | 0.0013 / 0.0002 / 0.0002 | 0.006 |
| 32 | gate / up / down | 0.0013 / 0.000 / 0.000 | 0.021 / 0.000 / 0.000 | 1.001 | 0.0013 / 0.0002 / 0.0002 | 0.008 |
| 39 | gate / up / down | 0.0005 / 0.000 / 0.000 | 0.024 / 0.000 / 0.000 | 1.001 | 0.0015 / 0.0002 / 0.0002 | 0.016 |

- The Frobenius norm of the mean of 384 experts is 0.054-0.064 of a single expert's norm. For 384 mutually independent matrices the expected value is 1/√384 ≈ 0.051.
- Subtracting the mean therefore *increases* the residual slightly (ratio > 1).
- The only measurable common component is a small one in the gate projection (cosine up to 0.02). It grows with depth.

### 2. Permutation-aware similarity: the matching gain is close to the null

| Layer | cos before | cos after Hungarian | max over 48 pairs | null: two Gaussian matrices after matching | ‖B′−A‖/‖B‖ after | cos to shared after alignment |
|---|---|---|---|---|---|---|
| 2 | 0.0001 | 0.0316 | 0.036 | 0.0285 | 1.390 | 0.036 |
| 12 | 0.0002 | 0.0329 | 0.052 | 0.0285 | 1.391 | 0.041 |
| 22 | 0.0003 | 0.0309 | 0.046 | 0.0285 | 1.398 | 0.041 |
| 32 | 0.0004 | 0.0297 | 0.036 | 0.0285 | 1.396 | 0.037 |
| 39 | 0.0006 | 0.0325 | 0.058 | 0.0285 | 1.389 | 0.052 |

- Alignment raises cosine from about 0 to about 0.03. Independent random matrices reach 0.0285 under the same procedure, so the real gain over the null is about 0.001-0.004.
- After alignment, the distance between two experts is still about √2 × their norm, which is what orthogonal matrices give.
- There is no hidden permutation-equivalent family of experts. The aligned 128-expert mean has cosine 0.02-0.04 to each member, and the residual against it is still 1.002× the expert's norm.

### 3. Compression curves (relative Frobenius weight error, mean of 32 experts, gate shown; up and down are within ±0.015)

| Rank r (of 2304) | 512 | 1024 | 1536 |
|---|---|---|---|
| Independent SVD, layer 2 / 12 / 22 / 32 / 39 | 0.713 / 0.697 / 0.699 / 0.721 / 0.709 | 0.494 / 0.484 / 0.487 / 0.505 / 0.494 | 0.306 / 0.301 / 0.304 / 0.316 / 0.308 |
| Aligned-mean + SVD delta, same layers | 0.715 / 0.699 / 0.702 / 0.723 / 0.711 | 0.496 / 0.486 / 0.489 / 0.507 / 0.496 | 0.307 / 0.303 / 0.305 / 0.317 / 0.309 |

- The singular spectra are flat, like a random matrix's: halving the rank leaves about 49% relative error.
- Adding any base (mean over 384, mean over 128, or aligned mean over 128) never helps at any rank. It is always 0.001-0.003 *worse*.
- **Shared basis:** the top 2304 of 5120 joint input directions capture 51-63% of the energy, against 45% for a perfectly isotropic set. Layer 2 is the most anisotropic (63%) and the later layers sit at 51-54%. That is some shared input subspace, but far too little to compress with.

### 4. Matched storage: error vs bits per weight

Weight error is relative Frobenius error averaged over gate, up and down and over the five layers. Output error is the mean relative output error over 8 experts × 1024 tokens, shown as min-max across the five layers.

| Method | Bits/weight | Weight error | Output error |
|---|---|---|---|
| RTN 4-bit, group 128 (re-quantising the FP4 weights) | 4.25 | 0.116 | 0.186-0.200 |
| RTN 3-bit, group 128 | 3.25 | 0.218 | 0.349-0.373 |
| RTN 3-bit on aligned-mean delta | 3.29 | 0.210 | 0.342-0.367 |
| RTN 2-bit, group 128 | 2.25 | 0.504 | 0.99-1.09 |
| Independent SVD, 4-bit factors (r ≈ 1122) | 3.0 | 0.476 | 0.68-0.72 |
| Aligned-mean + SVD delta, 4-bit factors | 3.0 | 0.482 | 0.69-0.73 |
| Mean-384 + SVD delta, 4-bit factors | 3.0 | 0.482 | 0.69-0.73 |
| Shared basis (Sub-MoE style), 4-bit coefficients (k ≈ 3593) | 3.0 | 0.490 | 0.66 (L2) - 0.77 |
| Independent SVD, 4-bit factors (r ≈ 748) | 2.0 | 0.619 | 0.83-0.86 |
| Aligned-mean + SVD delta, 4-bit factors | 2.0 | 0.625 | 0.83-0.87 |
| Shared basis, 4-bit coefficients | 2.0 | 0.669 | 0.85-0.92 |
| 8-bit factors (any method), 2-3 bits | 2.0-3.0 | 0.68-0.82 | 0.87-0.99 |

- At 3 bits per weight, every low-rank or shared method has **more than twice** the weight error of plain RTN at 3.25 bits (0.48 vs 0.22), and about twice the output error.
- 4-bit factors beat 8-bit factors at equal storage, because rank buys more than precision when the spectrum is flat.
- The shared basis beats independent SVD only in layer 2, the most anisotropic layer, at 3 bits (0.664 vs 0.689 output error). It is worse everywhere else.
- Output error is about 1.6-2× the weight error, because the gate × up product compounds the errors.
- **The small gain from RTN on the aligned delta** (3-bit: 0.210 vs 0.218; 4-bit: 0.102 vs 0.116) is *not* evidence of sharing. The base it subtracts holds about 0.1% of the energy, and the same gain appears with the unaligned mean over 384 experts. The most likely cause is that RTN on a uniform grid fits the FP4 E2M1 grid badly: subtracting any small dense matrix moves the values off the FP4 grid points. We have not run the control (subtracting an equal-norm random matrix), so this explanation is unconfirmed.

### 5. Comparison with literature figures (quoted, not reproduced)

- **Rate-distortion bound for an i.i.d. Gaussian source** (theory): relative error 2^−R gives 0.25 at 2 bits, 0.125 at 3 bits and 0.0625 at 4 bits.
- **QTIP** (Tseng et al., 2024, trellis-coded quantisation with incoherence processing), *quoted*: on an i.i.d. Gaussian source it reaches roughly 0.069 MSE at 2 bits, about 0.26 relative error and close to the 0.25 bound. At 3 bits it is close to the 0.125 bound. **EXL3** is based on the QTIP approach, and its author reports usable models at about 2-3 bits per weight. We have not measured EXL3 or QTIP on these weights. These figures come from the papers' own documentation and are approximate.
- The gap to our numbers: our simple RTN gives 0.22 at 3.25 bits and 0.50 at 2.25 bits, about 1.7-2× worse than QTIP-class quantisers. The best sharing or low-rank method gives 0.48 at 3 bits, about 3.8× worse than the 3-bit bound. Expert sharing would have to *beat* a trellis quantiser, not RTN, and it does not even beat RTN.

## Conclusion

- **In the released DeepSeek-V4.1-Flash checkpoint, the routed experts in each sampled layer are statistically indistinguishable from independent matrices** for every measure we used:
  - naive cosine;
  - permutation-aligned cosine (which matches the null);
  - residual against any common base;
  - joint spectra.
- **Expert sharing, delta-from-mean and Sub-MoE-style shared bases are therefore not promising as a way to go below about 3 bits.** At matched storage they are 2× worse than plain RTN and further still behind QTIP/EXL3-class quantisers.
- The experts already sit at 4.25 bits in FP4. Getting to 2-3 bits means fitting about 2304 × 5120 independent, near-full-rank numbers per expert into fewer bits. Per-weight vector or trellis quantisation (QTIP, EXL3, AQLM-style), with rotations or incoherence processing, is the right tool. Low-rank structure and shared structure are not there to exploit.
- Possible exceptions, all small:
  - a weak common gate component that grows with depth (cosine to the mean up to 0.024);
  - a mildly anisotropic shared input subspace in early layers.
  These might help as side information, for example a per-input-channel scale shared across experts, but not as a compression basis.

## Limitations

- Five of the model's layers were sampled. The statistics are very consistent across them, but other layers were not checked.
- Weight-space and random-input analysis only. Real activations are anisotropic and are routed: some experts see only a few directions, so activation-aware (data-weighted) similarity could differ from Frobenius similarity. Methods such as Sub-MoE/MoBE use calibration data and might find more redundancy in the *activation-weighted* norm. Phase 1 does not rule this out.
- The input distribution for the output-space test is assumed (Gaussian times the norm gain). Real hidden states have outlier channels.
- Hungarian alignment used a single objective: summed gate inner products plus |up+down| inner products. Other objectives (for example weight matching on activations, as in model-merging work) were not tried. Because the measured gain sits on the null, we would not expect large changes.
- RTN is a simple baseline. The QTIP/EXL3 figures are quoted, not measured, and the FP4 → uniform-grid mismatch slightly penalises RTN on these weights.
- Low-rank factors were quantised by RTN, not GPTQ-style. That penalises the SVD methods slightly, but not enough to close a 2× gap.
- An earlier numpy version of this analysis ran out of memory on a 26 GB machine. It was replaced by `analyse_gpu.py`, which keeps all 384 experts of one projection in bf16 (about 9 GB) on the GPU and checkpoints per stage.

## Recommended phase 2

1. **Activation-aware redundancy check**:
   - collect real routed activations (a few thousand tokens) for 2 or 3 layers;
   - repeat the alignment and the shared-basis analysis in the activation-weighted norm (as in Sub-MoE and MoBE).
   This is the only remaining way sharing could pay off. It is cheap to test on the stored weights plus captured activations.
2. **Measure the real alternative:**
   - quantise the same experts with EXL3 (QTIP-style trellis) at 2.0, 2.5 and 3.0 bits/weight;
   - report the same weight and output errors, so the literature figures above are replaced by measured ones;
   - then run perplexity on a small evaluation set.
3. **Control for the FP4 grid effect:** run RTN on W plus a random matrix of the same norm as the mean, to confirm that the small delta-RTN gain is a grid artefact.

## Reproducing

- Download: `python -I fetch_experts.py --meta META --out DATA/w --layers 2 12 22 32 39`, where META holds `config.json` and `model.safetensors.index.json` from the model repository.
- Analysis: `python -I analyse_gpu.py --root DATA/w --ckpt DATA/ckpt --out results --layers 22 2 12 32 39`. It needs about 12 GB of GPU memory and about 12 minutes per layer on a GB10. It resumes from `--ckpt` if interrupted.
- CSV tables: `python3 -I summarise.py results/`.
- `dq.py`, `sanity.py` and `nibble_test.py` are the numpy dequantiser and the format checks used to confirm the FP4/E8M0 layout. Nibble order cannot be determined from these statistics (see `results/sanity.json`). Low-nibble-first is the standard packing, and it was used throughout. All conclusions are invariant to it: swapping nibbles applies the same fixed permutation of input columns to every expert.
