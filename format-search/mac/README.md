# Part 20c, pilot, draft: the band format on a MacBook (M5 Max, 48 GB)

**Status: 31 Dec 2026, single runs, thinking off.** We wrote a Metal reader for the format and added it to a private copy of llama.cpp. Everything here is measured on the Mac unless marked.

## Speed, size and score
| build | expert bits | weights in RAM | peak process memory | writing tok/s | prompt tok/s (512) | HumanEval | KL wiki / code / thinking |
|---|---|---|---|---|---|---|---|
| 4-bit (UD-Q4_K_XL) | 5.31 | 24.5 GB | 28.7 GB | 88.2 | 1,925 | 153 | .023 / .012 / .023 (engine difference) |
| unsloth UD-IQ2_XXS | 2.42 | 11.9 GB | 16.0 GB | 104.1 | 2,585 | 151 | .262 / .156 / .212 |
| ours 2.0 | 2.00 | 11.1 GB | 14.9 GB | 86.6 | 1,177 | 151 | .238 / .101 / .149 |
| **ours 1.5** | 1.50 | **9.1 GB** | 12.7 GB | 87.4 | 1,213 | 151 | not measured here |
| ours 1.0 | 1.00 | 7.1 GB | 11.3 GB | 88.5 | 1,300 | 139 | .646 / .286 / .515 |

- **We are slower than unsloth's 2-bit build:** 17% at writing for 2.0 bits, and about half its speed at reading prompts. Likely reasons: our code is dearer to unpack, and our non-expert part is bigger (3.08 vs 2.15 GB). We have not separated the two.
- The 1-bit loss is real (17 problems lost, 3 won against 4-bit). The other scores are within noise.
- The reader is correct: unpacked weights match the reference decoder to 1e-7 on real layers.
- The same builds on a GB10 score 151 / 149 / 137 at 2.0 / 1.5 / 1.0 bits. Even the unmodified 4-bit model gives word-for-word equal answers on only 107 of 164 problems across the two machines, so engines alone cause such differences.

## Stricter marking with HumanEval+
The same answers, marked with the much larger EvalPlus test set (<https://github.com/evalplus/evalplus>; its data is not included).

| build | Mac | GB10 |
|---|---|---|
| 4-bit reference | 146 | 145 |
| ours 2.0 | 145 | 144 |
| ours 1.5 | 142 | 141 |
| EXL3 2.04 | - | 141 |
| unsloth 2-bit | 141 | - |
| ours 1.0 | 133 | 130 |

- Five hosted runs of the original (4 to 16 bits) score 144-147.
- Paired comparisons do not separate ours 1.5 or 2.0, EXL3 or unsloth from each other or from 4 bits. For ours 1.5 the closest call is 1 won and 7 lost against one 16-bit run (p = 0.07), so a small loss is possible.
- 1.0 bit is clearly worse than 4 bits (p = 0.002 on the Mac, 0.001 on the GB10).
- Results per problem: `results/strict_marks.csv`. Each cell is two digits: basic tests, then strict tests. EvalPlus marks some basic answers differently from our own marker, so its basic totals differ from the table above by up to 2.

## Guess-ahead: a helper guesses, the big model checks
Ours 1.5, tokens per second. MTP is the helper built into Qwen4; DFlash2 is a public one.

**24 new prompts, not used for tuning**
| setting | code | prose | mixed |
|---|---|---|---|
| no helper | 87.0 | 86.9 | 85.3 |
| MTP, 1 guess | 113.5 | **91.5** | 104.7 |
| MTP, 3 guesses | 144.7 | 80.3 | 111.9 |
| DFlash2, 3 guesses | 159.9 | 86.8 | 123.8 |
| DFlash2, 7 guesses | 197.4 | 71.1 | 117.5 |
| **DFlash2, up to 7, stops below 60% confidence** | **203.2** | 88.6 | **132.0** |

- One setting suits all three: **2.3x on code, 1.5x on mixed answers, almost nothing on prose (+2%)**. It is within about 3% of the best fixed setting for prose and beats every fixed setting for the rest.
- Without the confidence stop, 7 guesses make prose 18% *slower*.
- The stopping rule is an existing engine option, not our invention.
- All settings, and the 2.0-bit, unsloth and 4-bit builds, are in `results/guess_ahead.csv`, as milliseconds per token (1,000 divided by that gives tokens per second).

**Does it change the answers?** It should not, but some answers did change. For ours 1.5, 10 of 10 code answers and 8 or 9 of 10 prose answers stayed identical. Where they split, the two candidate words were nearly tied. The likely cause is rounding when several words are checked at once. Our first check compared the wrong words because of a script error, and was redone.
- For unsloth's build, most settings changed 6 of 10 code answers and all prose answers. That check failed to run, so the cause is unknown.
- **Still open:** the full coding test with guess-ahead switched on.

## Dropped: repairing the damage with a lookup table
Idea: learn an average correction for every 1-3 word sequence and add it before the output.

| build | wiki | code | thinking |
|---|---|---|---|
| unsloth 2-bit | 0.5% | -0.1% | 1.7% |
| our older 2-bit build | -0.1% | -0.6% | 1.6% |

Share of KL removed. That is far too little, so the idea is dropped. A planted error of the right kind was found (37% removed overall, 98% for common sequences), so the test itself works. It tests averaging only, not full retraining of the table.

## Mistakes fixed on the way
- The first scores were 0/40 because every request was refused. Discarded.
- One speed run (62.6 tok/s) overlapped another job. The clean run gave 86.6.
- The first wiki and code KL used 8 text chunks instead of the whole file. Repeated in full.

## Code
Not published for now.
