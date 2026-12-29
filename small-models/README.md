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
