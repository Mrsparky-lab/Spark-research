# What already existed

**Status: 31 Dec 2026, a limited search.** We read public code and model cards and ran nothing. Figures below are other people's and unverified. This is not legal advice.

## The ingredients of "band" are not new
| part of our format | earlier example |
|---|---|
| Trellis codes with a Hadamard rotation, 16x16 tiles, half-bit rates | QTIP paper, ExLlamaV3 (EXL3), flux-engine |
| A separate bit rate per expert | flux-engine, including its Qwen4 kernels |
| More bits for busier experts | flux-engine |
| Spreading one bit budget over all layers | flux-engine; also papers such as GEMQ, MC-MoE and MoPEQ (we read summaries only) |
| Rates below 1 bit | flux-engine, 0.5 bit for some matrices |
| Calibration that favours thinking text | partly: a public 1.6-bit DeepSeek build weights such tokens more |

The closest relative is a DeepSeek-V4.1-Flash recipe in flux-engine that averages 1.30 bits per expert weight. So we claim neither the ingredients nor "the lowest bits".

## What we claim
Only our own combination of these ingredients and the measurements. We found no earlier published test of Qwen4 with experts at 1.0 bit on average, but our search was limited.

## Why we do not rank our KL against published figures
- **Reference:** ours is a 4-bit model. Others use 8-bit or 16-bit.
- **Text:** ours is raw wiki, code and thinking text. Others mostly use chat. One public build reports 0.045 or 0.118 depending on which tokens are counted.
- **Sample size:** some published values rest on 24 to 48 positions.
- **Rest of the model:** some builds also squeeze the non-expert part to 4 bits. Ours stays at about 8.

## Ideas we took from reading (described, not copied)
| idea | outcome here |
|---|---|
| Unpack weights in on-chip memory when reading prompts | built separately from ExLlamaV3's MIT code; prompt reading went from 541 to 1,619 tok/s |
| A minimum importance for rare experts, a cap for extreme ones | simulated: no gain, dropped |
| Correct the output loudness of squeezed experts | simulated: 0.0-0.1%, dropped |
| A 0.5-bit rate | not tested |

## Licences
flux-engine (<https://github.com/TheApathy/flux-engine>, read at commit `44cec7f`) is **AGPL-3.0**. No code from it is used or included here. ExLlamaV3 is MIT.

## How far our claim goes
Our 2.0-bit build does less damage than EXL3 2.04 on **code and thinking text only**. On wiki the difference is not proven (95% range -.057 to +.010). Some of the gain may also come from calibration text that resembles our tests, not from the format.
