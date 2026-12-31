# Part 20d, pilot, draft: building the squeezed model faster

**Status: 31 Dec 2026, one GB10, single runs.** Same format and same recipe as our first builder; only the speed of the encoder changes.

## Result
| | old builder | fast builder, exact mode |
|---|---|---|
| Full 1.5-bit build of Qwen4-35B-A3B, 40 layers (measured) | 48 min 35 s | **28 min 13 s** |
| Damage vs the 4-bit reference (KL): wiki / code / thinking | .384 / .175 / .267 | .382 / .175 / .262 |

The two builds match within the uncertainty of the KL figures. The fast one was also packed with 8-bit scales, the old one was not. The fast builder is now our default.

## Per layer (measured, mean of layers 3, 20 and 36, seconds with loading and scoring)
| bits | old | exact (W128) | short start (W64) | error change, exact: mean / worst | error change, short start: mean / worst |
|---|---|---|---|---|---|
| 2.0 | 70.8 | 51.0 | 41.7 | +0.02% / +0.15% | +0.52% / +0.84% |
| 1.0 | 61.9 | 38.2 | 36.6 | +0.01% / +0.15% | +0.41% / +0.74% |

All values, per layer and test text, are in `results/layer_times.csv`. Five of the fast runs were slowed by disk reads, so these means slightly understate the gain.

## What made it faster
- About two thirds of a layer's time was the trellis search (51.7 of 76.0 s on layer 20 at 2 bits). Choosing the bit rates costs almost nothing (0.01 s).
- A new GPU kernel does the same search with a cheaper way of recording each choice. Its codes were identical to ExLlamaV3's in every benchmark: 6 bit rates, 4 sets each.
- W64 also shortens the pass that finds the start of each tail-biting ring. It is faster but no longer exact, so we keep it for drafts.

## What failed (CPU simulation on random tiles, error against the full search)
| idea | extra error | verdict |
|---|---|---|
| Merge trellis states, half as many | +5 to +9% | rejected |
| Keep only the best candidates, hash buckets, 4x fewer | +4 to +14% | rejected |
| Keep only the best candidates, exact sort, 4x fewer | +2.1 to +2.7% at 1-3 bits, bad at 4-5 | possible draft mode, not built |
| Start pass of 32 or 16 positions | +1.3 to +3.2% | too much loss |

## Not done
- No full build in W64 mode, so its effect on real KL is unknown.
- Splitting a build over two machines: launch, copy and merge were tested separately, never as one full build.

## Code
Not published for now.
