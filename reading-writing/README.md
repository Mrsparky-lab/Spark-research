# Part 21, draft: how a model reads and writes, and where the time goes

**Status: 31 Dec 2026. A desk study: no GPU tests were run for it.** Each number is marked: **[M]** measured by us, **[P]** published by others and not checked by us, **[E]** our own estimate or arithmetic.

## In short
1. Reading a prompt is limited by maths. Writing is limited by memory speed. They need different fixes.
2. The best way to write faster is guess-ahead: a small helper guesses, the big model checks. We have since measured it on a Mac: 2.3x on code, almost nothing on prose ([results](../format-search/mac/README.md)).
3. Squeezing the experts below 2 bits saves memory but hardly speeds up writing. They are only 11% of what is read per token.
4. The language the engine is written in matters little. What its GPU code does matters a lot.
5. The language the model writes in changes the token count: Kotlin about 1.3x Python, Swift about 1.2x.

## Writing: what is read from memory per token (Qwen4-35B-A3B, EXL3 2.04 build)
| part | GB | share |
|---|---|---|
| experts, 8 of 256 per layer | 0.26 | 11% |
| hyper-connection weights, kept at 16 bits | 0.69 | 30% |
| everything else | 1.35 | 59% |
| **total** | **2.29** | |

File sizes are [M], the split per token is [E]. At the GB10's 273 GB/s this allows about 119 tok/s [E]. EXL3 reaches 75.8 and our 2.0-bit build 69.9 [M]. Without guess-ahead, we expect no expert format to pass roughly 135 tok/s [E].

## Reading: far from the limit
- The GB10 sustains about 91 trillion 16-bit operations a second [M]. That would allow around 15,000 tok/s [E].
- Stock EXL3 reads a 512-token prompt at 1,686 tok/s [M]. Our format started at 527-570 because it unpacked every active expert into main memory first. A new on-chip reader has since raised it to **1,619** [M].

## Other ways to write faster (published, unverified)
| method | reported gain | our view |
|---|---|---|
| MTP, the helper built into Qwen4 | 1.2-1.7x on Qwen3.5-35B-A3B [P, 2602.06036] | tested by us, works |
| DFlash / DFlash2, guesses a block of 7 | 1.7-2.4x on Qwen3.5-35B-A3B [P, 2602.06036]; 2.85x on Qwen4 [P, 2612.42290] | tested by us, best on code |
| DSpine2, a newer block guesser | 3.15x on Qwen4 [P, 2612.42290, the authors' own test] | not tested |
| Diffusion models, fill in a whole block | 2.5x over Qwen2.5-7B [P, 2509.26328] | needs a different or retrained model |
| Early exit, layer skipping | 1.3-2.2x [P, 2404.16710, 2310.05424] | poor fit, guess-ahead gives more |
| Saving read prompts between chats | skips the repeated part | worth testing, no quality cost |

## Tokens needed for the same task [M]
Official Qwen4 tokenizer, comments removed, Python = 1.00. Rosetta Code, the 373 tasks solved in all 11 languages.

| language | tokens | 95% range |
|---|---|---|
| Ruby | 0.80 | |
| **Python** | **1.00** | |
| Swift | 1.17 | 1.09-1.24 |
| JavaScript | 1.31 | 1.16-1.38 |
| Kotlin | 1.34 | 1.25-1.43 |
| Java | 1.43 | |
| Rust / Go | 1.47 / 1.50 | |
| C++ | 1.75 | |

- People write in different styles, so treat these as averages. On short functions (MBXP) Kotlin is 1.19 and Java 2.66.
- In Kotlin, 29% of tokens are punctuation and 21% spacing. Removing indentation alone would save about 8%.
- Fewer tokens is not better code. We have not tested Qwen4's accuracy per language.

## What we decided against
- **A new programming language for models.** Published attempts save 10-18% of tokens and need retraining [P, 2404.16333, 2512.08266, 2601.09703].
- **Rewriting the engine in Rust or Mojo.** The time goes into GPU kernels, not the launching language.
- **Changing the tokenizer.** It needs retraining and would break the public helpers.

## Not settled
- Qwen4's own accuracy in Kotlin and Swift.
- Whether 8-bit hyper-connection weights are safe. We estimate 8-10% faster writing [E]. A public build that also squeezed other parts lost accuracy on arithmetic [P].

## Data
Inputs: the official Qwen4 tokenizer, `acmeism/RosettaCodeData` and `amazon-science/mxeval`. Counts are in `results/`.
