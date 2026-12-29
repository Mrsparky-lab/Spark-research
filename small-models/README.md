# Part 3 (pilot, draft): how few bits can a tiny language model live on?

**Status: pilot, draft.** One evening, one dataset, one seed per variant, ~20M-parameter models, 130M training tokens each. Treat the numbers as a first look and not as a result about large models.

## Question

Parts 1-2 looked at fitting a large mixture-of-experts model onto GB10 by compressing it after training. This part asks the opposite question: what happens if a model is *trained* to live in very few bits from the start? We considered three directions:

1. **Deep-thin ternary.** BitNet b1.58-style quantisation-aware training (weights in {-1, 0, +1} plus one scale per tensor), combined with the MobileLLM observation that small models gain from more, narrower layers at a fixed parameter count.
2. **Random network + learned switches.** Weights are fixed random numbers generated from a seed and are never trained. Training only learns a binary keep/drop mask over them (edge-popup / "supermask", Ramanujan et al. 2020). Storage is then about 1 bit per weight plus the seed.
3. **Seed-generated weights.** Store only seeds (and small coefficients) from which each weight block is regenerated, as in "SeedLM"-style compression.

The pilot covers 1 and 2. Both can be trained end to end with ordinary PyTorch in under an hour. Direction 3 is mostly a post-training compression method and needs a separate search loop, so it is listed under next steps.


> **Clock note (added after the runs):** from 01:19 (UTC) one node's GPU clock was capped at 2,200 MHz (normally ~2,500 MHz under load) for thermal reasons. Runs A, D and D-wide were partly trained after that. This affects only the training speed figures (tokens/s), not the validation losses, which are taken at a fixed token budget. Tokens/s figures were already not comparable across the two nodes.

## Method

- **Data:** [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). We used training shards 0-1 (1,059,779 stories, 234.3M tokens) and the official validation split (21,990 stories, 4.69M tokens). The validation set is never trained on.
- **Tokeniser:** byte-level BPE with 8,192 tokens, trained on the first 200k training stories (`prep.py`). All runs use the same token files.
- **Model:** decoder-only transformer with pre-RMSNorm, learned positions, GELU MLP (4x), head dim 64, and an output head tied to the token embedding. Context 256, batch 128 sequences (32,768 tokens per step).
- **Optimiser (all runs):** AdamW (0.9, 0.95), 2% warm-up, cosine decay to 10%, grad-clip 1.0, weight decay 0.1 on linear layers (0 for supermask scores). BF16 autocast.
- **Budget:** 3,967 steps = **129,990,656 tokens per run**, the same for every run (about 0.55 epochs of the shards used).
- **Learning rates:** chosen from a quick 6M-token check (single seed, so the check itself is noisy): A 1e-3 (3e-3 was worse), B 2e-3 (4e-3 was worse), C 4e-3 (2e-3 was clearly worse), D 1e-2 for scores (3e-2 was worse) with 2e-3 for embeddings.
- **Evaluation:** mean loss over the same 24 x 128 x 256 = 786k validation tokens every 4M training tokens. Samples use temperature 0.8, top-k 40, a fixed sampling seed and the same three prompts.

### Variants

Only the transformer linear layers (attention q/k/v/o and MLP) change between variants. In **every** variant, the token embedding (also the output head), the position embedding and the norm gains are ordinary trained parameters, counted separately below as BF16.

| Run | Linear layers | Layers x width | Heads | Linear weights | Embedding/norm params |
|---|---|---|---|---|---|
| A | normal BF16 | 8 x 448 | 7 | 19.27M | 3.79M |
| B | ternary QAT: absmean ternary weights, one FP scale per tensor, 8-bit per-token absmax activations, straight-through estimator, FP32 latent weights during training | 8 x 448 | 7 | 19.27M | 3.79M |
| C | ternary QAT as B, deep-thin | 16 x 320 | 5 | 19.66M | 2.71M |
| D | supermask: fixed signed-constant weights ±sqrt(2/fan_in)/sqrt(k) with seeded random signs; trained per-weight scores; top-50% by \|score\| per layer kept; straight-through gradient | 8 x 448 | 7 | 19.27M | 3.79M |
| D-wide | supermask as D, widened so linear-layer storage ≈ B | 8 x 576 | 9 | 31.85M | 4.88M |

Two notes on the variants:

- Ternary training here is *simulated* (fake-quantised in BF16 matmuls). There is no ternary kernel, so it gives no speed-up.
- The supermask's scores are full-precision trainable tensors. Training it therefore costs as much memory as normal training. Only the stored result is small.

## Results

All runs finished their full token budget with no non-finite losses and no loss spikes. The maximum gradient norm before clipping was 2.4-6.4.

| Run | Final val loss | Val ppl | Linear bits/weight | Linear layers packed | Linear after lzma | Embeddings (BF16) | Train tok/s, alone* | Train tok/s, in this run** |
|---|---|---|---|---|---|---|---|---|
| A dense | **1.621** | **5.06** | 16 | 38.5 MB | 27.2 MB | 7.58 MB | 190k | 55k (3 jobs/GPU) |
| B ternary | 1.708 | 5.52 | 1.60 (entropy 1.585) | 3.85 MB | 3.85 MB | 7.58 MB | 186k | 80k (2 jobs/GPU) |
| C ternary deep-thin | 1.709 | 5.52 | 1.60 (entropy 1.585) | 3.93 MB | 3.93 MB | 5.43 MB | 144k | 71k (2 jobs/GPU) |
| D supermask | 2.806 | 16.5 | 1.00 + 64-bit seed | 2.41 MB | 2.41 MB | 7.58 MB | 142k | 44k (3 jobs/GPU) |
| D-wide supermask | 2.711 | 15.0 | 1.00 + 64-bit seed | 3.98 MB | 3.98 MB | 9.75 MB | not measured | 38k (3 jobs/GPU) |

\* Measured in the 6M-token smoke test, one job alone on the GPU.
\** The main runs shared a GPU (A, D and D-wide on one Spark; B and C on the other), so these columns compare poorly across machines. The wall-time plot has the same caveat.

Ternary packing stores 5 trits per byte (1.6 bits) plus one 32-bit scale per tensor. The measured trit entropy is 1.585 bits, with roughly a third each of −1, 0 and +1, so lzma gains nothing. The supermask is a bit-packed mask with exactly 50% ones, so it is also incompressible. The "after lzma" figure for A is the BF16 weights compressed losslessly.

Validation loss at matched token counts:

| Tokens | A | B | C | D | D-wide |
|---|---|---|---|---|---|
| 16M | 2.371 | 2.463 | 2.527 | 3.693 | 3.595 |
| 32M | 2.041 | 2.151 | 2.166 | 3.247 | 3.160 |
| 64M | 1.801 | 1.907 | 1.915 | 2.961 | 2.876 |
| 96M | 1.678 | 1.777 | 1.783 | 2.851 | 2.765 |
| 130M | 1.621 | 1.708 | 1.709 | 2.806 | 2.711 |

![validation loss vs tokens](results/val_loss_vs_tokens.png)

![validation loss vs wall time](results/val_loss_vs_wall.png)

Per-run logs and summaries (including all samples) are in `results/<run>/`.

### Samples (same prompts, same sampling seed)

**A dense:** *Once upon a time, there was a little girl named Lily who* loved to bake cookies with her mom. One day, Lily's mom asked her to help her make some cookies, but she accidentally dropped Lily's cookie on the ground. Lily was sad, but then she had an idea. …

**B ternary:** *Tom and his dog went to the park. Suddenly,* they saw a big tree. The tree had a note that said "Do not climb". Tom and his dog did not know what the note said. Tom said, "I think it's a way to get there." The dog said, "No, I can't climb trees. I'm too small." …

**C ternary deep-thin:** *Tom and his dog went to the park. Suddenly,* they saw a big tree. They ran to it and started to climb. But the tree was too tall and they couldn't fit on it. Tom and his dog were sad. They wanted to solve the problem with the tree. …

**D supermask:** *The old man looked at the sky and said,* "I found a big, that the sky's beautiful and it was a beautiful meadow." The bird smiled and said, "No, the bird, I never wanted to be able to make it better. …"

**D-wide:** *Tom and his dog went to the park. Suddenly,* they heard a loud noise. It was not very bad. "Help! Help!" Lily cries. "Help, Lily. What are you doing?" …

A, B and C produce coherent short stories. D and D-wide produce TinyStories-like vocabulary and dialogue but lose track of who is doing what, and their grammar breaks down. One C sample shows garbled quote marks (`â€œ`). That encoding error is in the TinyStories source text itself and is not caused by the model.

## Reading the results

- **Ternary (B) costs +0.087 nats (ppl 5.06 → 5.52) for 10x smaller linear layers.** The gap stayed at about 0.09-0.11 throughout training and narrowed slightly towards the end. This matches the BitNet claim that ternary training has a fixed cost that becomes small at larger scale, but our ~20M-parameter test cannot show the "matches full precision" regime.
- **Deep-thin (C) ties with B here (1.709 vs 1.708).** C uses 28% less embedding memory (narrower width) and 2% more linear weights. It started slower and caught up by about 64M tokens. It is also slower per token (more, smaller layers). This pilot shows no MobileLLM-style gain. With one seed and one learning rate, a difference of ±0.01 is within the noise.
- **Random weights + switches (D) learn something real** (ppl 16.5, from 8,192 at initialisation), but they are far behind (+1.19 nats). Matching B's storage by making the network wider (D-wide) helps only a little (2.711). At equal stored bits for the linear layers, ternary training is much better on this task.
- **The embeddings dominate the stored size of the compressed models.** For B, 7.6 MB of BF16 embeddings sit next to 3.9 MB of ternary layers. Any next step that wants "the whole model in N MB" has to quantise the embedding/head too.

## Limitations

- Single seed per configuration. The learning rates come from a 6M-token check that is itself noisy. A and B were not tuned beyond two values each.
- Tiny scale: ~20M parameters and 130M tokens, on an easy dataset. The ranking may change at larger scale (the BitNet results suggest the ternary gap shrinks).
- Validation loss uses a fixed sample of 786k validation tokens, not the whole split.
- The throughput numbers are confounded by GPU sharing in the main runs. Ternary was simulated, so its speed says nothing about a real ternary kernel.
- Embeddings, the output head and the norms are BF16 in every variant. The supermask variant keeps trained embeddings, so its storage is "1-bit mask + seed" only for the linear layers.
- Only one supermask design was tested (k = 50%, signed constant). The original paper reports that wider networks and other k values matter. Training the scores costs as much memory as normal training.

## Recommended next steps

1. **Repeat B vs C with 3 seeds and a small LR sweep**, at 2-4x the parameter count, to see whether deep-thin pulls ahead as MobileLLM reports. Quantise the embedding/head too (e.g. 4-bit), so the whole model has a real size.
2. **Seed-generated weights test:** take the trained A and B, replace each 8-64-weight block with the best of 2^16 seeded pseudo-random bases plus a few 4-bit coefficients (SeedLM-style), and measure validation loss vs bits per weight against simple 2-3-bit quantisation of A. This is cheap: no training, just a GPU search.
3. **DeepSeek-teacher distillation:** once a large teacher model is available, have it generate or score a few hundred million tokens of short stories or simple Q&A. Then train the ternary student on its outputs/logits instead of raw TinyStories and compare against the same student trained on data alone. This tests whether a strong teacher closes the ternary gap.
4. Supermask, only if it is still of interest: try k ∈ {0.3, 0.7}, much wider networks, and masks over a *trained-then-frozen* initialisation. Otherwise drop it, because at equal storage it loses clearly to ternary training.

## Reproduce

```
python -I prep.py <dir with TinyStories parquet shards> <tok_dir> 8192
python -I train.py --name A --variant dense   --layers 8  --dim 448 --lr 1e-3 --tokens 130e6 --data <tok_dir>
python -I train.py --name B --variant ternary --layers 8  --dim 448 --lr 2e-3 --tokens 130e6 --data <tok_dir>
python -I train.py --name C --variant ternary --layers 16 --dim 320 --lr 4e-3 --tokens 130e6 --data <tok_dir>
python -I train.py --name D --variant supermask --layers 8 --dim 448 --lr 1e-2 --emb_lr 2e-3 --tokens 130e6 --data <tok_dir>
python -I train.py --name Dwide --variant supermask --layers 8 --dim 576 --lr 1e-2 --emb_lr 2e-3 --tokens 130e6 --data <tok_dir>
python -I plot.py <runs_dir>
```

Each run was launched as a memory-capped, low-priority systemd user unit. `guard.sh` stopped the jobs if free memory fell below 30 GB or if a large-model server started. The dataset, token files and checkpoints are not committed.

---

# Part 3d, pilot, draft: ternary B vs deep-thin ternary C at 4x the size, 3 seeds, 4-bit embeddings

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, alone on the GPU. 3 seeds per shape for the main comparison, 1 seed for the LR check. Everything is measured.

Question (from Part 3's next steps): Part 3 found ternary B (8 x 448) and deep-thin ternary C (16 x 320) tied at ~20 M linear weights. MobileLLM reports that deeper, thinner models win at small sizes. Does deep-thin pull ahead at a larger size, with more seeds, once the embeddings are quantised too so that the whole stored model has a real size?

## Setup

- Same data, tokeniser (8,192 BPE), context 256, batch 128, optimiser, schedule shape and validation slice as Part 3 (`train.py`, unchanged apart from the new `--emb_bits` option).
- **Both models are ternary QAT (as Part 3's B) with 77.07 M linear weights each** (~4x Part 3's 19.3 M):
  - **B**: 8 layers x d=896 (14 heads of 64)
  - **C, deep-thin**: 32 layers x d=448 (7 heads of 64), 4x deeper and half as wide
- **4-bit embeddings/head:** the tied token embedding (= output head) and the position embedding are fake-quantised during training (symmetric, one FP16 scale per 64 values of a row, straight-through estimator). The evaluated model is the stored model. Norm gains stay FP16.
- **LR check** (seed 1234, 6.0 M tokens, cosine over the short budget): 1e-3, 2e-3, 4e-3 for each shape.
- **Main runs:** best LR per shape, seeds 1234 / 1235 / 1236, **49.9 M tokens per run** (the same for every run; sized from the LR-check throughput so that the six runs fit in ~80 min). This is 0.38x Part 3's 130 M-token budget.
- `run_3d.py` runs the whole chain one job at a time.

## LR check (6 M tokens, one seed)

| shape | lr 1e-3 | lr 2e-3 | lr 4e-3 |
|---|---|---|---|
| B (8 x 896) | **4.010** | 4.122 | 4.430 |
| C (32 x 448) | **4.496** | 4.518 | 4.795 |

1e-3 was best for both shapes, and it is the **lowest value tried**, so the true optimum may be lower for one or both. At 4x the size, the best LR dropped from Part 3's 2e-3 (B) and 4e-3 (C). A 6 M-token check is noisy and favours whatever learns fastest early.

## Results (49.9 M tokens, lr 1e-3, 3 seeds)

| | B ternary, 8 x 896 | C ternary deep-thin, 32 x 448 |
|---|---|---|
| final val loss, mean (min-max over 3 seeds) | **1.835** (1.829-1.840) | 2.016 (2.009-2.024) |
| std over seeds | 0.006 | 0.007 |
| linear weights | 77.07 M | 77.07 M |
| linear layers packed (1.6 bits/weight) | 15.41 MB | 15.41 MB |
| embeddings + head (4-bit) + norms | 4.05 MB (7.58 M params) | 2.07 MB (3.81 M params) |
| **whole model, as stored** | **19.47 MB** | **17.48 MB** |
| train tokens/s (alone on the GPU) | 79.2 k | 49.5 k |
| train time per run | 10.5 min | 16.8 min |

Validation loss during training (mean of 3 seeds):

| tokens | B | C | C - B |
|---|---|---|---|
| 8 M | 2.828 | 3.335 | 0.507 |
| 16 M | 2.360 | 2.674 | 0.313 |
| 24 M | 2.136 | 2.371 | 0.235 |
| 32 M | 1.993 | 2.196 | 0.203 |
| 40 M | 1.898 | 2.088 | 0.190 |
| 49.9 M | **1.835** | **2.016** | **0.181** |

No run had a non-finite loss. Logs and summaries are in `results/3d/` (samples removed from the committed summaries). Both shapes write coherent TinyStories text at 49.9 M tokens; C's samples are a little less consistent about who is who.

## Reading the results

- **Deep-thin does not pull ahead at this size and budget. It is clearly behind:** 2.016 vs 1.835, a gap of 0.18 nats, about 25x the seed spread. The ranking held for every seed at every checkpoint.
- **The gap is shrinking** (0.51 → 0.31 → 0.20 → 0.18 nats at 8 / 16 / 32 / 50 M tokens), as in Part 3, where C started behind and tied B by ~64 M tokens. At 4x the depth it starts much further behind and closes more slowly. Whether it would tie or pass B with Part 3's full 130 M tokens is **not measured**. Extrapolating the curve suggests it would still be behind at 130 M (*estimate*).
- **At equal wall-clock C is worse still:** it trains at 0.63x B's token rate (more, smaller matmuls), so in B's 10.5 min it would have seen ~31 M tokens.
- **C is 2 MB (10%) smaller as stored**, because its embedding table is half as wide. With 4-bit embeddings the linear layers now dominate (15.4 of 17.5-19.5 MB), so the embedding saving that made deep-thin attractive in Part 3 is small here.
- **The larger ternary model is better than Part 3's at equal tokens:** B at 77 M linear weights reaches 1.84 at 48 M tokens, against ~2.0 for Part 3's 19 M-weight B at the same point (interpolated from Part 3's table), with 4-bit rather than BF16 embeddings. We did not run a BF16-embedding control at this size, so the cost of the 4-bit embeddings themselves is **not measured**.

## Verdict (3d)

- **No MobileLLM-style deep-thin win at ~77 M ternary linear weights, 50 M tokens:** the 8 x 896 model beats the 32 x 448 one by 0.18 nats (3 seeds each, spread ±0.007), trains 1.6x faster, and costs only 2 MB more as a whole stored model (19.5 vs 17.5 MB).
- **Caveats:** a short budget (0.38x Part 3's); a single shared LR (1e-3, the lowest tried, so the LR range may not have bracketed the optimum, especially for the deeper model); one depth/width pair; ternary only; no dense or BF16-embedding control at this size. MobileLLM's results are at 125-350 M parameters with far more tokens; this pilot does not reach that regime.
- **Next, if worth it:** 130 M+ tokens, LR 3e-4-1e-3, an intermediate shape (16 x 640), and a BF16-embedding control.

## Reproduce (3d)

```
python -I run_3d.py --code . --out <runs dir> --data <tok_dir> --main_minutes 80
```

---

# Part 3e, pilot, draft: 2-bit (4-level) weights vs ternary

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark, alone on the GPU, 3 seeds per variant. Everything is measured unless marked *quoted*.

Question: Part 3's ternary model B (1.58 bits of information per weight, stored at 1.6 bits) lost 0.087 nats against the dense model A. With 2 bits per weight there are 4 levels instead of 3. How much of the gap does the extra level buy, and does it matter which 4 levels?

Background (*quoted*): ParetoQ (Liu et al., Meta, 2025, arXiv:2502.02631) compares 1, 1.58, 2, 3 and 4-bit quantisation-aware training in one framework. It reports that ternary, 2-bit and 3-bit sit close together on the size-accuracy trade-off and generally beat 4-bit and binary, that below about 3 bits the trained weights move far from the original ones, and that the choice of grid matters a lot at these bit widths. For 2 bits it proposes a balanced grid without zero, {-1.5, -0.5, +0.5, +1.5} x scale ("Stretched Elastic Quant"), instead of the {-2, -1, 0, +1} grid that keeps zero. It also points out that 2-bit weights are easier for hardware than ternary.

## Setup

- Exactly Part 3's B: 8 layers x d=448, 7 heads, same data, tokeniser, context 256, batch 128, **130 M tokens**, AdamW, LR 2e-3 (B's LR, not re-tuned), 2% warm-up, cosine to 10%, BF16 autocast, 8-bit per-token activations, straight-through estimator, FP32 latent weights, embeddings/head/norms BF16. Only the weight grid of the linear layers changes (`train.py --variant quat_sym|quat_asym`).
- **Qs, symmetric:** levels {-1.5, -0.5, +0.5, +1.5} x s (no zero, ParetoQ's balanced grid), s = 1.25 x mean|w| per tensor.
- **Qa, asymmetric:** levels {-1, 0, +1, +2} x s (keeps zero, one extra positive level), s = 1.31 x mean|w| per tensor.
- The scale multipliers are the values that minimise rounding error for Gaussian weights. They are fixed, not learned. ParetoQ learns the scale, so this is a simpler version of its method, not a reproduction.
- Ternary B uses Part 3's absmean rule unchanged (multiplier 1.0). Two extra B seeds (1235, 1236) were run on this Spark next to Part 3's B (seed 1234, other Spark), to get a seed spread for ternary too.
- Seeds 1234 / 1235 / 1236. Same validation slice as Part 3 (786 k tokens).

## Results (130 M tokens)

| | dense A | ternary B | **2-bit symmetric Qs** | 2-bit asymmetric Qa |
|---|---|---|---|---|
| weight levels | BF16 | {-1, 0, +1} | {±0.5, ±1.5} | {-1, 0, +1, +2} |
| final val loss, mean of seeds | 1.622 (3 runs: 1.621 / 1.625 / 1.622)* | 1.707 (1.708 / 1.707 / 1.705)** | **1.678** (1.675 / 1.682 / 1.677) | 1.775 (1.769 / 1.768 / 1.788) |
| std over seeds | 0.002 | 0.0015 | 0.004 | 0.012 |
| gap to dense A | 0 | +0.085 | **+0.056** | +0.153 |
| linear bits per weight, stored | 16 | 1.60 (5 per byte) | 2.00 (4 per byte) | 2.00 (4 per byte) |
| level use | | 33 / 34 / 33% | 16 / 34 / 34 / 16% | 31 / 42 / 22 / 5% |
| entropy (bits/weight) | | 1.585 | 1.896 | 1.75 |
| linear layers packed | 38.5 MB | 3.85 MB | 4.82 MB | 4.82 MB |
| linear layers after lzma | 27.2 MB | 3.85 MB | 4.63 MB | 4.27 MB |
| whole model (BF16 embeddings 7.58 MB) | 46.1 MB | 11.4 MB | 12.4 MB | 12.4 MB |
| train tok/s (alone on the GPU, simulated quantisation) | 183 k | 181 k | 181 k | 181 k |

\* A: Part 3 (seed 1234), Part 5a's A2 (seed 1235) and the Part 10 rerun (seed 1234, other Spark). \** B: Part 3 (seed 1234, other Spark) plus seeds 1235 and 1236 here.

Validation loss at matched token counts (mean of seeds; A is Part 3's single run):

| tokens | A | B | Qs | Qa |
|---|---|---|---|---|
| 16 M | 2.371 | 2.454 | 2.424 | 3.006 |
| 32 M | 2.041 | 2.143 | 2.113 | 2.360 |
| 64 M | 1.801 | 1.905 | 1.877 | 2.003 |
| 96 M | 1.678 | 1.776 | 1.746 | 1.849 |
| 130 M | 1.621 | 1.707 | **1.678** | 1.775 |

(B at 16-96 M is the mean of seeds 1235/1236.) All 8 runs finished with no non-finite losses. All write coherent TinyStories text. Logs and summaries are in `results/3e/` (samples removed).

## Reading the results

- **The balanced 2-bit grid beats ternary by 0.029 nats** (1.678 vs 1.707), about 8x the seed spread, and the order held for every seed at every checkpoint. It closes about a third of the ternary-to-dense gap (0.085 → 0.056).
- **The grid matters more than the bit count.** The asymmetric grid that keeps zero is **worse than ternary** (1.775, +0.068), even though it has one more level. Its extra +2 level is used by only 5% of weights, and the grid clips large negative weights at -1 while letting positive ones reach +2. It also learned much more slowly early on (3.01 vs 2.42 at 16 M tokens) and has the widest seed spread. This matches ParetoQ's point that at 2 bits the balanced grid without zero is the one to use. Part of Qa's loss may come from our fixed scale (not learned), *not measured*.
- **Cost in size:** 2-bit packs exactly 4 weights per byte, ternary 5 per byte (3^5 = 243 ≤ 256), so the linear layers are 25% larger (4.82 vs 3.85 MB). With BF16 embeddings the whole model grows only 8% (12.4 vs 11.4 MB). Qs's levels are close to uniform (entropy 1.90 bits), so lzma saves only 4%.
- **Kernel simplicity (not measured, reasoning):** a 2-bit code is a plain bit field, so unpacking is a shift and a mask, every byte has the same layout, and the four values fit a tiny lookup table or a two-step multiply-add. Ternary at 5 per byte needs a division-by-3 decode (or a 243-entry table) per byte. Ternary at 2 bits per weight (the usual GPU kernel layout) wastes the fourth code, and then the 2-bit grid gets an extra level for free. Our training simulates quantisation in BF16, so none of this shows up in tok/s here.
- **Size-matched view:** at the same 2 bits per weight that a GPU ternary kernel usually uses anyway, Qs is strictly better. At equal stored bytes (ternary packed 5 per byte), ternary is 20% smaller for 0.029 nats more loss. We did not train a ternary model 25% wider to test equal bytes directly.

## Verdict (3e)

- **Use the balanced {±0.5, ±1.5} 2-bit grid over ternary when the kernel stores 2 bits anyway:** −0.029 nats (−1.7%) at no extra memory in that layout, 3 seeds each, spread ≤0.004.
- **Do not use a 2-bit grid that keeps zero ({-1, 0, +1, +2}):** worse than ternary here.
- **Caveats:** ~20 M linear weights, 130 M tokens, one LR (ternary's), fixed scale multipliers instead of ParetoQ's learned scale, embeddings BF16. Dense A's three runs are from two Sparks.

## Reproduce (3e)

```
python -I train.py --name Qs --variant quat_sym  --layers 8 --dim 448 --lr 2e-3 --tokens 130e6 --seed 1234 --data <tok_dir>
python -I train.py --name Qa --variant quat_asym --layers 8 --dim 448 --lr 2e-3 --tokens 130e6 --seed 1234 --data <tok_dir>
```
`run_3e.sh` runs all eight jobs one after another.
