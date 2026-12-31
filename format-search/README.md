# Part 20, pilot, draft: Qwen4-35B-A3B with 1.5-bit experts

**Status: one day (31 Dec 2026), two GB10 Sparks and one MacBook, single runs.** Everything is measured unless marked. "1.5 bits" describes the routed experts only, side information included. The other parts stay at about 8 bits, and the 20.5B-value word table stays on SSD.

## In short
- With **1.5-bit experts** the model needs **9.1 GB** for its weights, without the word table. The 4-bit version needs 24.5 GB.
- It solves 149 of 164 HumanEval problems, against 151 for 4 bits. That gap is within noise, but the test is easy. A harder one could still show damage.
- **1.0 bit does not hold up:** 137 of 164, a real loss.
- We are not faster than EXL3 at similar quality. We are smaller.

## Results (thinking off, same script and settings for every row)
| experts | weights without word table | HumanEval | KL vs 4-bit: wiki / code / thinking | writing tok/s | prompt tok/s (512) |
|---|---|---|---|---|---|
| 4-bit reference | 24.5 GB | 151 | 0 | - | - |
| EXL3 2.04 | 11.3 GB | 150 | .268 / .157 / .206 | 75.8 | 1,686 |
| ours 2.0 | 11.1 GB | 151 | .243 / .103 / .152 | 69.9 | 527, old reader |
| **ours 1.5** | **9.1 GB** | **149** | .382 / .175 / .262 | 70.9 | **1,619**, new reader* |
| ours 1.0 | 7.1 GB | 137 | .648 / .288 / .518 | 72.9 | 570, old reader |

Speeds: ExLlamaV3 on one GB10. All low-bit rows use the same 8-bit non-expert part.
\* Measured on a second 1.5-bit build with a slightly different spread of bits. With the old reader, 1.5 bits read 541 tok/s.

- **Against EXL3 2.04 at 2.0 bits,** our damage is lower on code and on the model's own thinking text. On wiki the difference is not proven.
- **At 1.5 bits our damage is higher than EXL3 2.04** on all three texts. We trade some damage for 2.2 GB.
- **Noise:** two hosted runs of the same 16-bit model differ on 8 problems. Our 2.0-bit build and the 4-bit one also differ on 8.
- **Stricter tests (HumanEval+):** ours 1.5 141, EXL3 2.04 141, ours 2.0 144, 4 bits 145. See [`mac/`](mac/README.md).

## What it is, briefly
The weights use ExLlamaV3's trellis code. Our part is deciding where the bits go: more to the parts the model uses most. These pages share results only. The method, file layout and code are not published for now.

## What went wrong
- **Our first 2-bit build had lower KL but worse coding** (31 of 40 with thinking on, against 36 for EXL3). Its calibration text never used the experts the model needs for thinking, so parts of those experts got no bits. Adding the model's own thinking text fixed it.
- **A 40-problem test misled us.** 1.0 bit scored 34 of 40 and looked usable. The full 164 showed the loss.
- **Repairing the 1-bit build did not help coding.** Retraining its scales cut KL by about 15%, but the score went from 137 to 134, which is no measurable change.

## Limits
- One model, one run per build, one easy coding test. With thinking off the test cannot see overthinking.
- Our calibration text resembles our KL test texts more than EXL3's does. Part of the gain may come from that.
- About ten very basic HumanEval problems have look-alikes in our calibration prompts. Without them the 2-bit scores keep the same order.
- No code or model files are included, so these results cannot be reproduced from this folder. Please read them as our own measurements.
- A harder test with thinking on has not been run at 1.5 bits yet. We will update this page.

## More
[`PRIOR-ART.md`](PRIOR-ART.md): what already existed. [`mac/`](mac/README.md): MacBook results and guess-ahead. [`hosted-reference/`](hosted-reference/README.md): the original model's scores. [`build-speed/`](build-speed/README.md): faster building.
