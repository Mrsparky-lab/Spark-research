# Part 13, pilot, draft: Ergo 1.1T on two GB10s at 1.6 bits

**Status: pilot / draft.** Measured 30-31 Dec 2026. Every number comes from one run (greedy, one seed, one prompt set), and the only quality test is HumanEval. Numbers are *measured* unless marked *quoted*.

Amazon's Ergo is a 1.1-trillion-parameter mixture-of-experts model (256 routed experts, top-8, plus a shared expert). Its smallest official release is MXFP4 at 622 GB. Two DGX Spark (GB10) boxes have 2 x 121 GiB of unified memory between them. This part asks whether the model can be squeezed far enough to run on that pair at all, how fast it runs, and how much quality is left.

This folder is the overview (sub-parts 13b, 13d, 13e). The engine work (13c: speculative decoding, tensor split, CUDA fixes) has its own write-up in [`../ergo-two-node-engine/`](../ergo-two-node-engine/).

## Answer first
- **It fits and it runs.** Ergo at **1.635 bits per weight is 210.5 GiB**, about a third of the 622 GB MXFP4 release. The routed experts use IQ1_S (1.56 bpw) and the rest uses Q4_K to Q6_K. It runs across both GB10s with llama.cpp RPC over a 200G direct link.
- **Most of the quality survives.** Full HumanEval (164 problems, greedy, thinking off): **151/164 (92.1%)**. The original model, through a hosted API, scored **156/164 (95.1%)** under slightly different settings (see caveats).
- **Speed:** 9.6 tok/s plain. With Amazon's own DSpark draft model, coding runs at **~16 tok/s** (15.9-17), with the same HumanEval score. Prose does not gain (~8.5 tok/s).
- **Splitting each layer across the two boxes (tensor split) made it 2.4x slower**, not faster: 3.9 vs 9.5 tok/s.
- **Big models tolerate extreme quantization far better than small ones.** The same IQ1_S expert format cost Qwen4-35B-A3B 45 of 154 HumanEval problems in Part 15 (109/164). Even IQ1_M, at a slightly higher 1.75 bpw, only reached 127/164 there. Ergo lost 5 problems.
- **Ergo is now parked.** It answered the question we had. It uses both boxes, leaves 2-8 GiB free, and runs at single-digit to mid-teens tok/s. The next stage of the work is about compression *methods*, tested on smaller models first.

## Headline results

| what | Ergo 1.635 bpw (ours, two GB10s) | original Ergo (hosted, quoted provider format MXFP4) |
|---|---|---|
| size | **210.5 GiB** | 622 GB (MXFP4 release) |
| HumanEval 164, pass@1 | **151/164 (92.1%)** (DSpark engine) | **156/164 (95.1%)** |
| HumanEval fixed 40-problem subset | 37/40 (plain and DSpark, same 3 misses) | 36/40 (read from the 164 run) |
| decode, plain llama.cpp RPC (tg128) | 9.6 tok/s | - |
| decode with DSpark drafter, p_min 0.5 | code 15.9-17, maths 13.4, prose ~8.5 tok/s | - |
| decode with `-sm tensor` over the link | 3.9 tok/s (2.4x slower) | - |
| prefill (pp512, plain) | 161-172 tok/s | - |
| free memory while serving | 2-8 GiB per box | - |
| completion tokens for HE164 | 34.4k | 127.5k (includes minimal reasoning) |

HumanEval misses on the full 164 (`results/he164-miss-comparison.json`):
- both fail **5**: /32, /38, /50, /132, /145;
- only ours fails **8**: /91, /93, /102, /127, /129, /130, /140, /163;
- only the original fails **3**: /103, /116, /160.

So the net cost of 1.6-bit quantization on this test is about 5 problems out of 164, but the two models do not simply fail on the same problems.

## 13b: the build
- **Source:** the MXFP4 GGUF release (622 GB). It was streamed straight from the model hub through an HTTP mount and requantized on the fly, so it was never stored on disk. Quantizing is CPU-bound (~2-3 min per expert tensor), so the stream was not the bottleneck.
- **Imatrix:** a public Ergo importance matrix (128 x 512-token chunks).
- **Tool:** mainline llama.cpp (29 Dec 2026), `llama-quantize --allow-requantize --keep-split --imatrix`. Requantizing from MXFP4 is unavoidable here, because no BF16 GGUF was used. Wall time: 6 h 43 min on one box, including a ~1 h 40 min heat pause while another job shared the machine.

| tensor group | type | bpw | size |
|---|---|---|---|
| routed experts ffn_up/down_exps (63 layers x 2) | IQ1_S | 1.5625 | 196.9 GiB |
| attention qkv + output (64 layers) | Q4_K | 4.5 | 5.0 GiB |
| shared expert up/down (63 layers) | Q4_K | 4.5 | 4.4 GiB |
| dense block 0 ffn_up/down | Q5_K | 5.5 | 0.34 GiB |
| output head | Q6_K | 6.56 | 1.64 GiB |
| token embeddings | Q4_K | 4.5 | 1.13 GiB |
| norms, router, post-expert norms, biases | F32 | 32 | ~1.0 GiB |
| **total** | | **1.635** | **210.47 GiB** |

- **Why IQ1_S and not IQ1_M:** with IQ1_M experts (1.75 bpw) the file would be ~234 GiB, which doesn't fit in two boxes with room for the KV cache. A better 1.75-bit format (ik_llama.cpp's IQ1_KT, which won in Part 15) has no Ergo support and would not fit either.
- **A bug had to be fixed first.** Stock llama.cpp overflows FP16 in Ergo's ReLU² down projections on some prompts (HumanEval/13 triggered it on CUDA). The NaN then poisoned the server, and every later request came back empty. Our first HumanEval-40 pass scored 4/40 for that reason and is **invalid**. Applying the open upstream PR #34342 fixed it, with no speed change (tg128 9.62 vs 9.64).
- **Plain serving:** `ggml-rpc-server` on box B over the direct link (RoCEv2 RDMA negotiated automatically), `llama-server` on box A with `-ngl 99 -ts 1/1 -fa on -c 8192 -np 1`. llama-bench: pp512 172.1 ± 1.0, tg128 9.64 ± 0.10 tok/s.
- **Memory:** at peak, box A had 119 of 121 GiB in use and box B 114. This is below the 30 GB free margin we normally keep. It held for the runs here, but there is no room for long contexts.

## 13c (summary): a faster engine
The full write-up is in [`../ergo-two-node-engine/`](../ergo-two-node-engine/).
- **DSpark speculative decoding** with Amazon's own 3.24B drafter (Ergo-dspark, converted to Q8_0) needed four fixes on top of PR #34342 to run on CUDA + RPC:
  1. pin the drafter to one GPU (`-devd CUDA0`);
  2. turn off draft-side GPU sampling;
  3. turn off flash-attention for the draft model, whose K/V values overflow FP16 inside FA;
  4. keep the shared output head on the drafter's GPU.
- **Result:** HumanEval-40 37/40, the same misses as without the drafter, at a median 15.9 tok/s vs 9.35. On a fixed 5-prompt set, code ran at 16.4-17.3 tok/s, maths 13.4, prose and lists 8.5-8.9 (slightly *below* the plain 9.3).
- **The confidence cut-off is essential.** With `--spec-draft-p-min 0.5`, 69% of drafted tokens were accepted. Without it, 22% were, and prose fell to 5.5 tok/s. At 0.7 the overall speed was 9.8.
- **Tensor split is the wrong tool on this link.** `-sm tensor` over RPC needs two all-reduces per layer, i.e. 128 network round trips per token. Layer (pipeline) split crosses the link once. Measured tg128 3.94 vs 9.52, pp512 54 vs 161. Making it work at all needed an exact rescale of the FFN input (x0.25 into the layer, x4 on the router) in place of the per-token overflow guard.

## 13d: full HumanEval on the fast engine
- **Why a full (Tier-3) run:** Ergo passed the 40-problem screen at 37/40 on both engines, and it is a full-size model we might have used.
- **Setup:** the 13c DSpark engine (p_min 0.5), context 32k (64k left 0.2 GB free on box A), `-ts 33/31` to move ~2 layers to box B. Greedy, thinking off, max 1024 tokens, same runner as the 40-problem screen. Tests run in a network-less sandbox.
- **Result:** **151/164 (92.1%)**, median decode 15.96 tok/s, 34.4k completion tokens, ~43 min wall. The 3 misses from the 40-problem screen (/32, /132, /140) are among the 13.

## 13e: the original Ergo as a reference
- To see what quantization cost, the same 164 problems were sent to the original Ergo on a hosted API (one provider pinned, no fallbacks; the provider serves MXFP4 according to its listing, which we did not verify). The same prompt, the same answer extraction and the same sandbox were used.
- That endpoint does not allow reasoning to be switched off. We used `reasoning effort: minimal`, the closest setting to our local thinking-off. It still produced ~3.7x more completion tokens (127.5k vs 34.4k).
- **Result: 156/164 (95.1%).** Total cost about US$0.30.
- A first pass had network-proxy errors on about half the requests. Only the failed requests were re-sent. The scored file has no errors.

## What worked and what didn't
**Worked**
- Aggressive mixed quantization of a 1.1T MoE: tiny experts (IQ1_S) with a 4-6-bit trunk, guided by an imatrix, streamed from the hub without storing the source.
- Pipeline split over a 200G direct link with RDMA: simple, and the fastest of the options we tried.
- DSpark speculative decoding for code: +70% at the same HumanEval score.
- Upstream PR #34342 for the FP16 overflow. Without it, the results look like a broken model rather than a bug.

**Didn't work, or only partly**
- Tensor split across the two boxes: 2.4x slower, because of per-layer network synchronisation.
- DSpark for prose: no gain, slightly slower. The drafter costs ~20% per step even when it drafts almost nothing.
- Speculative output is not bit-identical to plain greedy decode. Texts split at near-ties after 50-480 characters, because batched verification uses different kernels and summation order. HumanEval was unchanged.
- Memory headroom: 2-8 GiB free per box. This is enough for single-user code generation at 8-32k context, but not for long contexts or several users.

## Caveats
- **One run, one seed, greedy.** No error bars. On 164 problems, a 5-problem gap (151 vs 156) is within what a different seed, prompt or provider could move.
- **HumanEval only.** It is short, well-known Python code. It says nothing about long context, reasoning, chat quality or other languages, and it may be in the training data of both models.
- **Not a like-for-like comparison with the original.** Ours ran with thinking off; the hosted original ran with minimal reasoning (it cannot be turned off there) on a provider's MXFP4 build, with that provider's own runtime.
- **Small samples on the screen.** The 40-problem subset (`he40-ids.txt`: ids 0, 4, ..., 156) is a cheap screen. Its 37/40 is roughly ± 4 problems.
- **Two different engines.** The 151/164 came from the DSpark engine. Its 40-problem score matched the plain engine exactly, but the full 164 was not repeated without the drafter.
- The Qwen4 comparison is between different models of very different size, on the same test, with the same expert format. It shows a trend, not a controlled scaling law.

## Conclusion
A 1.1-trillion-parameter MoE lost about 5 of 164 HumanEval problems when its experts were cut to ~1.56 bits, and it then fit on two desktop GB10 boxes at about a third of its smallest official size. A 35B MoE (Qwen4-35B-A3B, Part 15) lost 45 problems with the same expert format. Big MoE models seem to carry enough redundancy that very low-bit experts mostly still work, while small ones break first. That is consistent with what others have reported for 1-2-bit quants of very large models, but this is one pilot on one test.

The practical limits are speed (9.6 tok/s plain, ~16 tok/s for code with the drafter) and memory (almost none spare). We are parking Ergo here. Better methods (formats, mixed precision, repair) are cheaper to find and prove on smaller models, which are also harder to compress. They will come back to big models only once they win there.

## Files
- `scripts/quant.sh`: the exact `llama-quantize` recipe (tensor types above).
- `scripts/tensors.py`: dumps the tensor table and metadata from the GGUF shards (used to compute the size table).
- `scripts/humaneval_run.py`: the HumanEval runner (OpenAI-compatible endpoint; greedy; network-less sandbox). Local runs send `enable_thinking: false`; hosted runs send `reasoning effort: minimal`.
- `results/he40-local-base-summary.json`: 40-problem screen, plain engine (13b).
- `results/he164-local-dspark-summary.json`: full HumanEval, DSpark engine (13d).
- `results/he164-original-hosted-summary.json`: full HumanEval, original Ergo on a hosted API (13e).
- `results/he164-miss-comparison.json`: which problems each model failed.
- Engine scripts, patches and speed results: [`../ergo-two-node-engine/`](../ergo-two-node-engine/).
- No weights are included. The drafter and the base model are under the Amazon Ergo Open-Weights License.
