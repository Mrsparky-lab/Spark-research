# Part 10, pilot, draft: "MrSparky v0", a small hybrid model built from what won earlier

**Status: pilot / draft.** One session (29 Dec 2026), one DGX Spark (GB10), alone on the GPU, **one seed per model**. Everything is measured unless marked *quoted* or *estimate*. Tiny scale (~20 M linear weights, 130 M tokens of TinyStories): read it as a first look, not as a result about large models.

## Idea

Combine the ingredients that looked good in earlier pilots into one architecture, make each one switchable, and test it against a normal Transformer at the same data, tokeniser and token budget:

| ingredient | from | in v0 |
|---|---|---|
| ternary linear weights, trained from scratch | Part 3 (B: +0.087 nats for 10x smaller linear layers) | BitNet b1.58-style QAT, as Part 3 B |
| hybrid sequence mixing: a fixed-size-state mixer in most layers, full attention in 1 of 4 | new here | layers `M M M A M M M A` (M = Mamba-2, A = softmax attention) |
| a product-key memory layer in place of one FFN | Part 5a (1.611 vs dense 1.621-1.625) | layer 5 (of 0-7), 65,536 value rows |
| wide-and-shallow rather than deep-thin | Parts 3 and 3d | 8 layers x d=448 |
| no position embedding | new here | the Mamba layers carry order (as in Jamba, *quoted*), so the model is not tied to the 256-token training length |

**Mixer choice.** We used **Mamba-2 (SSD)** because it has the cleanest small pure-PyTorch reference: the "SSD minimal" listing in `state-spaces/mamba` (`mamba_ssm/modules/ssd_minimal.py`, from Dao and Gu 2024, "Transformers are SSMs", arXiv:2405.21060). The repository is **Apache-2.0** (licence file checked 29 Dec 2026). Our `model_v0.py` rewrites that listing without einops, with one B/C group shared by all heads, and adds a step-by-step recurrent decoder. No custom CUDA or Triton kernels are used, so nothing has to be built for GB10. The chunked scan was checked against a plain recurrence in FP64 (max error 2e-14). Gated linear attention and RWKV-7 have good references too, but their fast versions depend on Triton kernel libraries, and their plain-PyTorch versions are slow token-by-token loops.

## Setup

- Data, tokeniser (8,192 BPE), context 256, batch 128, **130 M tokens**, AdamW (0.9, 0.95), 2% warm-up, cosine to 10%, grad-clip 1, BF16 autocast, same validation slice (786 k tokens): all as Part 3 (`train_v0.py`).
- Mamba-2 mixer: expand 1 (inner width 448), head dim 64 (7 heads), state 64, conv 4, chunk 64. Its in/out projections are ternary in ternary models. Conv, A, dt bias, D and norms are FP32/BF16 and counted as "other".
- Memory layer: Part 5a's product-key layer with a smaller table (2 x 256 sub-keys, 65,536 rows of d=448, 4 heads, top-32). Value rows BF16.
- LR check for v0 (6 M tokens, one seed): 1e-3 → 2.991, **2e-3 → 2.907**, 4e-3 → 3.113. Ternary models use 2e-3 (also Part 3 B's LR), the dense v0 ablation uses 1e-3 (Part 3 A's LR).
- **Dense A and ternary B were re-run on this Spark** for fair timing. A: 1.6216 (Part 3: 1.621). B: 1.7053 (Part 3: 1.708; Part 3e seeds: 1.707, 1.705).
- Sizes are "as stored": ternary 5 weights per byte plus one FP32 scale per tensor, everything else BF16.

## Results: quality and size (130 M tokens)

| model | what changes | val loss | vs A | linear weights | stored size: linear + table + other = whole | train tok/s | peak train mem |
|---|---|---|---|---|---|---|---|
| **A** | dense Transformer, learned positions | **1.622** | 0 | 19.27 M | 38.5 + 0 + 7.6 = **46.1 MB** | 183 k | 4.9 GiB |
| **B** | ternary Transformer, learned positions | 1.705 | +0.084 | 19.27 M | 3.9 + 0 + 7.6 = **11.4 MB** | 180 k | 5.1 GiB |
| **v0** | ternary + hybrid + memory layer + NoPE | 1.673 | +0.051 | 17.28 M | 3.5 + 58.7 + 7.9 = **70.1 MB** | 82 k | 7.7 GiB |
| v0 − ternary | dense weights | **1.609** | **−0.013** | 17.28 M | 34.6 + 58.7 + 7.9 = 101.2 MB | 83 k | 7.7 GiB |
| v0 − hybrid | all 8 layers attention (still NoPE) | 1.740 | +0.119 | 18.12 M | 3.6 + 58.7 + 7.9 = 70.2 MB | 122 k | 5.5 GiB |
| **v0 − memory** | FFN in every layer | **1.671** | +0.050 | 18.43 M | 3.7 + 0 + 7.4 = **11.1 MB** | 106 k | 7.2 GiB |
| v0 deep-thin | 16 x 320 (attention in layers 3, 7, 11, 15; memory in layer 10) | 1.726 | +0.105 | 18.45 M | 3.7 + 41.9 + 5.9 = 51.5 MB | 65 k | 10.4 GiB |

Validation loss at matched token counts:

| tokens | A | B | v0 | v0 − ternary | v0 − hybrid | v0 − memory | v0 deep-thin |
|---|---|---|---|---|---|---|---|
| 16 M | 2.379 | 2.459 | 2.250 | 2.231 | 2.586 | 2.255 | 2.307 |
| 32 M | 2.043 | 2.143 | 2.015 | 1.956 | 2.184 | 2.020 | 2.062 |
| 64 M | 1.804 | 1.905 | 1.831 | 1.760 | 1.937 | 1.831 | 1.875 |
| 96 M | 1.680 | 1.775 | 1.730 | 1.657 | 1.810 | 1.728 | 1.778 |
| 130 M | 1.622 | 1.705 | 1.673 | 1.609 | 1.740 | 1.671 | 1.726 |

No run had a non-finite loss. Logs, summaries and benchmark output are in `results/<model>/`.

**Ablation reading (one seed each; Part 3e puts the seed spread of these models at ~0.002-0.004):**

- **Hybrid mixing is the ingredient that helps.** Swapping 6 of 8 attention layers for Mamba-2 layers is worth 0.067 nats in the ternary model (v0 − hybrid 1.740 → v0 1.673), and the dense hybrid (1.609) beats the dense Transformer A (1.622) by 0.013. Caveat: the "− hybrid" model also has no position embedding, so part of its loss is NoPE hurting a pure-attention model. Against B (ternary, learned positions, no memory, 1.705) the v0 − memory model is still 0.034 better at almost the same size (11.1 vs 11.4 MB).
- **The memory layer does nothing here** (v0 1.673 vs v0 − memory 1.671), while adding 58.7 MB of BF16 table, about 5x the rest of the model. Part 5a's gain (0.010) used a 16x larger table (1 M rows) in two layers. We shrank it to keep the model small, and at this size the gain is gone. *Not tested:* a larger table, or a ternary/4-bit table.
- **Ternary still costs ~0.064 nats** inside the hybrid (1.609 → 1.673), about the same as in the plain Transformer (0.084). Part 3e's 2-bit balanced grid would likely shave ~0.03 off that (*estimate*, not run in this architecture).
- **Deep-thin loses again** (1.726 vs 1.673), and trains 1.3x slower. This agrees with Part 3d.
- **Training speed:** the pure-PyTorch Mamba-2 scan trains at 82-106 k tok/s against 180 k for the Transformers. This comes from our implementation (many small einsums, FP32 scan), not from the architecture: the fused Triton kernels exist but were deliberately not used. At equal wall-clock, A would have seen ~2x the tokens. So the hybrid win above holds **at equal tokens, not at equal training time** with this code.

## Results: generation speed and memory vs context

Batch 1 and batch 16, synthetic random-token prompts, then 120 greedy decode steps timed (8 warm-up steps first). "Cache" is the attention KV cache plus Mamba conv/SSM state. "Peak extra" is the peak GPU memory above the weights during prefill + decode. A and B have learned positions only up to 256, so for longer contexts their position table was extended with random rows. Their timings are valid, but their outputs past 256 are meaningless.

| model | batch | context | prefill k tok/s | decode tok/s | ms per step | cache | peak extra |
|---|---|---|---|---|---|---|---|
| A (dense) | 1 | 256 | 66 | 1,022 | 0.98 | 5 MiB | 0.02 GiB |
| A | 1 | 4 K | 294 | 801 | 1.25 | 58 MiB | 0.10 GiB |
| A | 1 | 32 K | 194 | **315** | 3.18 | **450 MiB** | 0.82 GiB |
| A | 16 | 256 | 342 | 12,140 | 1.32 | 84 MiB | 0.13 GiB |
| A | 16 | 4 K | 329 | 2,873 | 5.57 | 924 MiB | 1.7 GiB |
| A | 16 | 32 K | 203 | **438** | 36.6 | **7.0 GiB** | 13.2 GiB |
| v0 − ternary (dense hybrid) | 1 | 256 | 33 | 537 | 1.86 | 2 MiB | 0.02 GiB |
| v0 − ternary | 1 | 4 K | 137 | 540 | 1.85 | 15 MiB | 0.16 GiB |
| v0 − ternary | 1 | 32 K | 107 | **485** | 2.06 | **113 MiB** | 1.3 GiB |
| v0 − ternary | 16 | 256 | 143 | 8,407 | 1.90 | 32 MiB | 0.18 GiB |
| v0 − ternary | 16 | 4 K | 122 | 5,526 | 2.90 | 242 MiB | 2.6 GiB |
| v0 − ternary | 16 | 32 K | 115 | **1,493** | 10.7 | **1.8 GiB** | 20.8 GiB |
| B (ternary Transformer) | 1 / 16 | 32 K | 75 / 80 | 218 / 422 | 4.59 / 37.9 | 450 MiB / 7.0 GiB | 1.4 / 21.9 GiB |
| v0 (ternary hybrid) | 1 | 256 / 4 K / 32 K | 25 / 74 / 60 | 288 / 290 / 289 | 3.46 | 2 / 15 / 113 MiB | up to 1.4 GiB |
| v0 | 16 | 256 / 4 K / 32 K | 58 / 64 / 63 | 4,544 / 3,878 / **1,328** | 3.5 / 4.1 / 12.0 | 32 / 242 / 1,810 MiB | up to 21.9 GiB |
| v0 − memory | 16 | 32 K | 66 | 1,357 | 11.8 | 1.8 GiB | 21.9 GiB |

What this shows:

- **The cache is 4x smaller, as designed**: only 2 of 8 layers keep a KV cache. The Mamba state is fixed (7 heads x 64 x 64 FP32 per layer, ~0.7 MiB per sequence for six layers). At batch 16 and 32 K context: 1.8 GiB vs 7.0 GiB.
- **Decode speed stays flat with context.** At batch 16 and 32 K the dense hybrid decodes **3.4x faster** than A (1,493 vs 438 tok/s) and the ternary v0 3.1x faster than B (1,328 vs 422). At batch 1 the hybrid barely slows down from 256 to 32 K (537 → 485 tok/s), while A falls from 1,022 to 315.
- **At short context the hybrid is slower** (batch 1, 256: 537 vs 1,022 tok/s). Our Mamba decode step is ~20 small PyTorch kernels per layer and is launch-bound. A fused step kernel or CUDA graphs would fix most of that (*estimate*). The ternary models are slower still at decode because our inference path still applies the 8-bit activation fake-quantisation on every call, and the weights are stored as BF16 after ternarising. There is no ternary kernel, so ternary gives **no speed-up** here, only size.
- **Prefill peak memory is worse for the hybrid** (21-22 GiB at batch 16 x 32 K, vs 13 GiB for A): the plain-PyTorch chunked scan materialises FP32 intermediates for the whole sequence. Chunking the prefill or using the fused kernel would remove this. The decode-time cache is the fair comparison.
- Prefill is 2-3x slower in tok/s for the hybrid (same reason: unfused scan).

## Results: long-range recall

**Passkey (zero-shot), 40 trials per length:** a sentence `The secret password is "w1 w2 w3".` is inserted into TinyStories text at a random depth. The prompt ends with `The secret password is "` and the model decodes greedily. **Every model scored 0% exact at every length**, including 256 tokens (word accuracy ≤ 1.7%, control 0%). A 20 M-parameter model trained only on 256-token children's stories has never seen this task, so this test cannot separate the models. We report it as uninformative, not as a failure of one architecture.

So we added a **copy test** that needs no instruction following (`recall_v0.py`, 48 trials per gap). A 32-token span of real text appears, then D tokens of other text, then the same span again. We measure top-1 accuracy on tokens 2-32 of the repeat. A control uses a different first span. **Copy gain = test − control** (percentage points):

| model | gap 64 (len 128) | gap 192 (len 256) | gap 1 K | gap 4 K | gap 16 K | control accuracy at 16 K (plain language modelling) |
|---|---|---|---|---|---|---|
| A | +5.4 | +2.0 | n/a | n/a | n/a | n/a (learned positions) |
| B | +5.7 | +1.9 | n/a | n/a | n/a | n/a |
| v0 | +6.9 | +1.7 | +0.1 | −0.1 | +0.1 | 36% |
| v0 − ternary | +7.4 | +2.0 | −0.3 | +0.2 | +0.2 | 37% |
| v0 − hybrid (all attention, NoPE) | +6.1 | +1.9 | +0.3 | +0.1 | −0.1 | **17%** (breaks past 256) |
| v0 − memory | +5.7 | +1.9 | +0.4 | −0.1 | +0.1 | 37% |
| v0 deep-thin | +6.2 | +2.0 | +0.3 | +0.1 | +0.1 | 37% |

- **Within the training length all models copy a little, and about equally** (+5-7 points at gap 64, +2 at gap 192). These models learned only weak copying from TinyStories.
- **Beyond the training length nobody recalls anything** (copy gain ≈ 0 at 1 K-16 K, ±0.4 points is noise). Training on 256-token sequences does not teach 16 K-token recall, for any architecture.
- **But the hybrids keep working as language models out to 16 K tokens** (control accuracy 36-37%, against 39-42% at short gaps). The all-attention NoPE model collapses past its training length (17%). So the hybrid generalises in length but does not use the extra length.

## Verdict (Part 10)

- **Best v0 at this scale = ternary + hybrid (3 Mamba-2 : 1 attention), no memory layer, no position embedding:** val loss **1.671** at **11.1 MB** stored, against ternary B 1.705 at 11.4 MB and dense A 1.622 at 46.1 MB. It closes ~40% of the ternary gap at equal tokens, and at long context it has a 4x smaller cache and 3x faster batched decode.
- **What helped:** hybrid mixing (−0.067 nats in the ternary model, −0.013 in dense, where it beats the dense Transformer).
- **What did not:** the small memory layer (no gain, +58.7 MB) and deep-thin (+0.05 worse, slower).
- **What we could not show:** long-range recall. All models, including the dense Transformer, are trained at 256 tokens only. A training run with long sequences (and a recall-style task in the data) is needed before the hybrid's long-context advantage means more than "fast and small cache".
- **Costs of this code:** training is ~2x slower than the Transformer at equal tokens, short-context decode is slower, and prefill uses more memory, all because the Mamba-2 path is unfused plain PyTorch. Ternary gives size only, not speed, without a ternary kernel.
- **Caveats:** one seed per model; LR tuned only for v0 (ablations reuse it); "− hybrid" is also NoPE; parameter counts differ by up to 6% (17.3-18.5 M linear); one dataset at tiny scale.

**Next, if worth it:** train with 2-4 K sequences plus some synthetic recall data; try 2-bit balanced weights (Part 3e) in v0; use the fused Mamba-2 kernels (or CUDA graphs for decode) to get a fair wall-clock comparison; drop the memory layer or make it much larger and low-bit.

## Files

- `model_v0.py`: the switchable model (ternary/dense linear layers, Mamba-2 SSD mixer in plain PyTorch, attention, FFN, product-key memory), with prefill and step-by-step decoding.
- `train_v0.py`: training (same loop as Part 3).
- `bench_v0.py`: decode consistency check, speed and memory vs context, zero-shot passkey.
- `recall_v0.py`: copy test.
- `run_p10.sh`, `run_recall.sh`: the order the jobs ran in.

Decode consistency check (full-sequence logits vs prefill + step-by-step decoding): exact for the attention-only models. For Mamba models the maximum logit difference is 0.09 (dense) and 0.2-0.36 (ternary) on logits of magnitude ~18, from BF16 rounding in the chunked vs recurrent paths (amplified by ternary activation rounding).

## Reproduce

```
python -I train_v0.py --name A  --quant dense   --pattern AAAAAAAA --pos learned --mem_layers "" --lr 1e-3 --data <tok_dir> --out <runs>
python -I train_v0.py --name V0 --quant ternary --pattern MMMAMMMA --pos none    --mem_layers 5  --lr 2e-3 --data <tok_dir> --out <runs>
python -I bench_v0.py  --ckpt <runs>/V0/ckpt.pt --data <tok_dir> --out bench_V0.json
python -I recall_v0.py --ckpt <runs>/V0/ckpt.pt --data <tok_dir> --out recall_V0.json
```
Tokeniser and token files come from `small-models/prep.py`. Jobs ran as memory-capped, low-priority user units with a guard that stopped them if free memory fell below 30 GB or a large-model server started. Checkpoints and data are not committed.
