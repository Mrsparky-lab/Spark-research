# Part 3b, pilot, draft: seed-generated weights (no training)

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, one model, one encoding run per setting. Everything is measured unless marked *estimate*.

Question: Part 3 asked how few bits a tiny language model can live on if it is *trained* for it. Here, the dense model **A** from Part 3 (`small-models/`: 8 layers, d=448, 19.27 M linear weights, val loss 1.621) is compressed **after** training, with no further training. Each small block of weights is stored as the seed of a pseudo-random generator plus a few 4-bit coefficients, as in SeedLM. How does that compare with plain round-to-nearest quantisation at the same bits, and with model **B**, which was *trained* ternary (1.6 bits)?

Reference: R. Shafipour, D. Harrison, M. Horton, J. Marker, H. Bedayat, S. Mehta, M. Rastegari, M. Najibi, S. Naderiparizi, "SeedLM: Compressing LLM Weights into Seeds of Pseudo-Random Generators", arXiv:2410.10714, 2024 (title, authors and number checked on arXiv). This is a small re-implementation of the idea, not their code. SeedLM targets 3-4 bits on large models (Llama 2/3) and has a hardware (FPGA) angle that we did not test.

## Method

- **Encoding** (`seed_weights.py`): each row of every attention (qkv, o) and MLP (fc1, fc2) matrix is cut into blocks of C consecutive weights. A block is approximated as `w ≈ U(seed) · (q · 2^e)`:
  - `U(seed)` is a C × P matrix of pseudo-random numbers in [-1, 1), regenerated from a 16-bit seed;
  - `q` is P signed 4-bit integers (-8..7);
  - `e` is a 4-bit per-block exponent, relative to one per-tensor maximum.
- Storage per block is 16 + 4P + 4 bits, so **bits/weight = (20 + 4P) / C**.
- For each block the encoder tries **all 65,535 seeds** on the GPU. For each seed it solves the least-squares fit, quantises the coefficients and keeps the seed with the lowest squared error *after* quantisation. Precomputing the per-seed Gram matrices turns the search into a few large matrix multiplications per chunk of blocks. Encoding the whole model took 2.6-11 minutes per setting on the Spark (the early runs shared the GPU).
- **Generators**: "lfsr" is a 16-bit Galois LFSR (taps 0xB400). The seed is the start state, every following state is one matrix entry, and a 16-bit state maps linearly to [-1, 1), as in SeedLM. "hash" is a counter-based integer hash (splitmix-style).
- **Untouched in every variant**: token embedding (tied output head), position embedding and norm gains stay BF16, as in Part 3. Bits/weight below count only the linear layers.
- **Baselines at similar bits**:
  - **RTN group quantisation**: asymmetric, b bits per weight plus an FP16 scale and a b-bit zero point per group of g weights. Bits/weight = b + (16 + b)/g. Per-group clipping is searched over 9 ratios. Data-free, no calibration, no GPTQ.
  - **Post-training ternary**: model B's quantiser (absmean, per-tensor scale) applied to A without training.
  - **Ternary-trained B** from Part 3 (1.6 bits; ternary from the start of training, with B's 8-bit activations).
- **Validation**: the same 24 × 128 × 256-token slice as Part 3 (`np.random.RandomState(0)`), BF16 autocast. Re-evaluating A gives 1.6207 and B gives 1.7076, the same as the Part 3 numbers (1.621, 1.708).

## Results

| bits / weight (linear layers) | seed-generated (SeedLM-style) | RTN group quantisation | other |
|---|---|---|---|
| 16 | | | **A, BF16: 1.621** |
| 4.5-4.6 | **1.630** (C=8, P=4, 4.5 bits) | 1.628 (4-bit, g=32, 4.63 bits) | |
| 4.0-4.2 | **1.642** (C=8, P=3, 4.0 bits; hash generator 1.639) | 1.634 (4-bit, g=128, 4.16 bits) | |
| 3.3-3.6 | **1.672** (C=8, P=2, 3.5 bits) | 1.670 (3-bit, g=64, 3.30 bits); 1.662 (3-bit, g=32, 3.59 bits) | |
| 3.1 | | 1.682 (3-bit, g=128, 3.15 bits); 1.855 (2-bit, g=16, 3.13 bits) | |
| 2.56-2.57 | **1.800** (C=14, P=4, 2.57 bits) | 1.967 (2-bit, g=32, 2.56 bits) | |
| 2.25-2.29 | **1.964** (C=14, P=3, 2.29 bits); 2.004 (C=16, P=4, 2.25 bits) | 2.065 (2-bit, g=64, 2.28 bits) | |
| 2.0-2.14 | **2.289** (C=16, P=3, 2.0 bits) | 2.104 (2-bit, g=128, 2.14 bits) | |
| 1.6 | **3.569** (C=32, P=8, 1.63 bits) | | post-training ternary of A: **4.593**; **ternary-trained B: 1.708** |

Val loss; lower is better. The relative weight error of every variant is in `results/results.json` (`rel_mse_linear`).

Other measurements:

- **The seed search is what makes it work.** On 65,536 blocks of one tensor (C=8, P=3), the best of 65,535 seeds gives a relative squared error of 0.0157. Always using the same single seed gives 0.632, i.e. 40x worse.
- **The generator hardly matters.** LFSR vs hash: 0.0157 vs 0.0141 relative error on that sample; whole-model loss 1.642 vs 1.639 at 4 bits.
- **The seeds are incompressible.** Almost all 65,535 seeds get used, with an entropy of 15.9 of 16 bits, so lossless compression of the stored seeds would gain nothing.

## Verdict

- **3.5-4.5 bits: no gain.** The seed method was slightly *worse* than plain group RTN at about the same bits (1.642 at 4.0 bits vs 1.634 at 4.16; 1.672 at 3.5 vs 1.670 at 3.3). Both lose under 0.05 nats against BF16. At these bit rates on this model, simple quantisation is just as good and much cheaper to encode.
- **2.2-2.6 bits: a clear win over RTN at equal bits.** At 2.57 bits, seed weights reached 1.800 against 1.967 for 2-bit RTN with g=32 (2.56 bits). At ~2.28 bits it was 1.964 vs 2.065. This is the range where seed weights sit on the quality-vs-bits frontier of the methods tried here. Plain 3-bit RTN at 3.15 bits (1.682) is still much better, for 0.6 more bits.
- **At 2.0 bits and below it breaks down**, like every post-training method here: 2.289 at 2.0 bits, and 3.57 at 1.63 bits.
- **Training for low bits wins by a wide margin at ~1.6 bits.** The ternary-trained model B (1.708 at 1.6 bits) beats every post-training variant below 3 bits, including seed weights at 2.57 bits (1.800). Post-training ternary of A collapses (4.59) and seed weights at the same storage reach 3.57. For a tiny model that can be trained cheaply, train it to the target bit width. Seed weights are a post-training option for when re-training is not possible.
- **Caveats:** one tiny model (19 M linear weights), one dataset and one run per setting. The RTN baseline is deliberately simple: no GPTQ/AWQ, no calibration data. A stronger baseline would likely narrow or close the 2.2-2.6-bit gap. *Estimate.* We did not measure decode speed. Generating weights from seeds trades memory bandwidth for compute, which is the main point of SeedLM on bandwidth-bound hardware, but our implementation only *reconstructs* the weights, for evaluation.

## Files

| file | what |
|---|---|
| `seed_weights.py` | encoder (seed search on the GPU), RTN and post-training-ternary baselines, evaluation on the Part 3 validation slice |
| `guard.sh` | safety guard: `guard.sh <unit-prefix> <log>` stops the runs if memory or disk runs low or a large LLM server container (`LLM_SERVER_PATTERN`) starts |
| `results/results.json` | every run: bits/weight, val loss, relative weight error, encoding time, seed usage |

Run: `python -I seed_weights.py --ckpt <Part 3 A checkpoint> --tern_ckpt <Part 3 B checkpoint> --configs lfsr:16:8:3,...` (each config is `generator:K:C:P`; C must divide 448 and 1,792). No weights or checkpoints are committed.
