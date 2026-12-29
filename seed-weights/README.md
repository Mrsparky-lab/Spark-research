# Part 3b, pilot, draft: seed-generated weights (no training)

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, one model, one encoding run per setting. Everything is measured unless marked *estimate*. **See Part 3c below:** the 2.2-2.6-bit win over RTN does not hold against a calibrated (GPTQ-style) baseline.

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

---

# Part 3c, pilot, draft: seed weights against a stronger post-training baseline (2.0-2.6 bits)

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, model A from Part 3, one run per setting. Everything is measured. **This part changes the 3b verdict.**

3b compared seed weights only with plain round-to-nearest (RTN), which is data-free. Its own caveat said a stronger baseline would probably narrow or close the 2.2-2.6-bit gap. Here the same model is tested against two stronger post-training quantisers. Seed weights are also given the same calibration data as the strongest one.

## Methods (`seed_vs_ptq.py`)

All methods quantise only the linear layers, as in 3b. Validation uses the same fixed 24 × 128 × 256-token slice (A re-evaluates to 1.6207). Calibration, where used, is **128 × 256 tokens from the TinyStories train split** (seed 11), so it never overlaps the validation slice.

- **RTN**: 3b's baseline. Asymmetric, FP16 scale + b-bit zero per group, 9-ratio clip search. Bits = b + (16 + b)/g.
- **HQQ-style** (Badri & Shaji, "Half-Quadratic Quantization", 2023, blog/code release; re-implemented here, not their code): data-free, zero point optimised by half-quadratic splitting with an l_0.7 error, FP16 scale + FP16 zero (bits = b + 32/g). Two starts were tried: min/max (as in HQQ), and 3b's clip search ("HQQ+clip").
- **GPTQ-style** (Frantar et al., "GPTQ", arXiv:2210.17323, 2022; re-implemented): error-compensated rounding with a per-layer Hessian H = XᵀX from calibration activations, 1% damping, Cholesky form. Layers are quantised in forward order, and each Hessian is taken on activations from the already-quantised earlier layers. Group scale/zero (with the same clip search) are computed from the error-updated weights at the start of each group of g columns. There is no act-order. Bits are the same as RTN.
- **seed (3b)**: 3b's SeedLM-style code, data-free. 3b's numbers are reused. `seed_C14_P3` was re-run as a check: 1.9636 vs 3b's 1.964.
- **seed in GPTQ**: the same seed code, used as the quantiser *inside* the GPTQ loop. Each block of C input columns is seed-coded for all rows at once, then the Hessian-weighted error is pushed onto the remaining columns (block OBS update, as in GPTVQ). This gives the seed code the same calibration data as GPTQ.
- **seed-on-residual**: 2-bit RTN (group g) plus a seed-coded residual W − RTN(W), with long blocks (C = 64 or 112) and P = 1-4 coefficients. Bits = 2 + 18/g + (20 + 4P)/C. Data-free. **GPTQ + seed-residual** uses the same code (2-bit grid + seed residual per block of 64 columns) as the quantiser inside GPTQ.

## Results

Val loss, lower is better (A in BF16: 1.621). Bits per weight count the linear layers only.

| bits/weight | RTN (3b) | HQQ / HQQ+clip | **GPTQ** (calibrated) | seed, data-free (3b) | **seed in GPTQ** (calibrated) | seed-on-residual, data-free | GPTQ + seed-residual |
|---|---|---|---|---|---|---|---|
| 2.00 | | | | 2.289 (C16 P3) | **1.814** (C16 P3) | | |
| 2.14 | 2.104 (g128) | | **1.780** (g128) | | | | |
| 2.25 | | 2.163 / 1.999 (g128) | | 2.004 (C16 P4) | **1.747** (C16 P4) | | |
| 2.28-2.29 | 2.065 (g64) | | **1.769** (g64) | 1.964 (C14 P3) | **1.738** (C14 P3) | | |
| 2.36-2.46 | | | | | | 1.964 / 1.947 / 1.917 (g128 + C112 P1 / P2 / P4) | |
| 2.50-2.53 | | 2.000 / 1.989 (g64) | | | | 1.898 (g128 + C64 P1); 1.945 / 1.927 (g64 + C112 P1 / P2) | **1.737** (C64 P1) |
| 2.56-2.58 | 1.967 (g32) | | **1.738** (g32) | 1.800 (C14 P4) | **1.694** (C14 P4) | 1.873 (g128 + C64 P2) | **1.726** (C64 P2) |
| 3.15-3.25 | 1.682 (3-bit g128) | 1.684 / 1.680 (3-bit g128) | **1.647** (3-bit g128) | | | | |

Encoding time on the Spark: RTN/HQQ under 1 s per model, GPTQ ~10-12 s, seed (data-free) 3-11 min (3b), seed in GPTQ 3-7 min, seed-on-residual 11-33 s. All runs are in `results/results_3c.json`.

## What this shows

- **Against a calibrated baseline, data-free seed weights lose.** GPTQ at 2.28 bits (1.769) beats the 3b seed code at 2.29 bits (1.964) by 0.20 nats. At 2.56-2.57 bits GPTQ gives 1.738 against seed's 1.800. Even 2-bit GPTQ at 2.14 bits (1.780) beats every data-free seed setting tried, including 2.57 bits (1.800). **3b's "clear win at 2.2-2.6 bits" was a win over a weak baseline only.**
- **With the same calibration, the seed code keeps a smaller edge.** Inside the GPTQ loop it beat grid GPTQ at about equal bits: 1.738 vs 1.769 at 2.28-2.29 bits (−0.031), 1.747 at 2.25 bits vs GPTQ's 1.769 at 2.28, and 1.694 vs 1.738 at 2.56-2.57 bits (−0.044). At 2.0 bits it reached 1.814, against 2-bit GPTQ at 2.14 bits (1.780). These are single runs, but the gap is the same sign and size at every matched point. Encoding takes 20-40× longer than GPTQ.
- **HQQ-style data-free optimisation hardly helps on this model.** From a min/max start it was *worse* than 3b's clip-searched RTN (2.163 vs 2.104-2.065), and it spends 2-bit-group budget on an FP16 zero point. Started from the clip search it beat RTN by ~0.07-0.1 nats at 2 bits, but with 0.1-0.2 more bits/weight, and by nothing at 3 bits. It stayed behind data-free seeds at about equal bits (1.999 at 2.25 vs 2.004; 1.989 at 2.5 vs seed 1.800 at 2.57). This is a simple re-implementation (only the zero point is optimised), so a tuned HQQ may do better.
- **Seed-on-residual is not worth it.** Data-free, it beat RTN and HQQ at the same bits (1.898 at 2.52, 1.873 at 2.58, vs RTN 1.967 at 2.56). It lost to plain seed weights at the same bits (1.800 at 2.57). Inside GPTQ it only matched plain GPTQ (1.737 / 1.726 vs 1.738) and lost to the seed code in GPTQ (1.694). A long-block residual with one or two coefficients carries too little information to fix 2-bit rounding error.
- **None of this changes the sub-2-bit picture.** Every post-training method here is far from the ternary-*trained* model B (1.708 at 1.6 bits). 3-bit GPTQ (1.647 at 3.15 bits) is the cheap way to stay within 0.03 nats of BF16.

## Verdict (3c)

- **The 3b seed win does not survive a fair baseline.** With calibration data, plain GPTQ-style rounding beats data-free seed weights by 0.06-0.20 nats at 2.2-2.6 bits.
- **The seed code is still the better quantiser *inside* GPTQ** at 2.0-2.6 bits, by ~0.03-0.04 nats at matched bits on this model (single runs). This is a much smaller effect than 3b suggested, and it costs 20-40× more encode time. Without calibration data, seed weights remain the best data-free option tried at 2.2-2.6 bits (vs RTN, HQQ-style and seed-on-residual).
- **Seed-on-residual: negative.** It is worse than plain seeds data-free and no better than GPTQ when calibrated.
- **Caveats:** one tiny model (19.3 M linear weights), one dataset, one run per setting, simple re-implementations of GPTQ (no act-order, 128 calibration sequences) and HQQ (zero point only), and no decode-speed measurement.

## Files (3c)

| file | what |
|---|---|
| `seed_vs_ptq.py` | RTN, HQQ-style, GPTQ-style, seed in GPTQ, seed-on-residual (data-free and in GPTQ); calibration Hessians from train-split text; evaluation on the Part 3 validation slice |
| `results/results_3c.json` | every run: bits/weight, val loss, relative weight error, encoding time |

Run: `python -I seed_vs_ptq.py --ckpt <Part 3 A checkpoint>`. No weights or checkpoints are committed.
