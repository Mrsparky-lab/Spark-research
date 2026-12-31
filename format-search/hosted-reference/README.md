# Reference scores from the original model on a hosted API

**Status: 31 Dec 2026, one run each.** Full HumanEval (164 problems), thinking off, greedy, answers capped at 2,048 tokens. Each run was pinned to one host and one precision.

| precision | solved | strict tests (HumanEval+) |
|---|---|---|
| 16-bit, host A | 154/164 | 146 |
| 16-bit, host B | 154/164 | 147 |
| 8-bit | 151/164 | 144 |
| 4-bit, host A | 154/164 | 147 |
| 4-bit, host B | 152/164 | 144 |

No answer hit the cap and none used thinking tokens. Results per problem: `results/per_task.csv`.

## How to read this
- **Noise floor:** the two 16-bit runs disagree on 8 problems, 4 each way. The two 4-bit runs disagree on 6. A gap of two or three problems therefore means nothing.
- **Not a controlled comparison.** We sent the same messages and settings as in our local tests, but the hosts use other engines and build the final prompt themselves.
- The hosted 4-bit models are not the same file as our local 4-bit reference, which scored 151 (GB10) and 153 (Mac).
- The score order does not follow precision (4-bit host A beat 8-bit). This test is too easy to separate precisions this close.
- The strict column uses the EvalPlus marker. See `../mac/` for all builds.
