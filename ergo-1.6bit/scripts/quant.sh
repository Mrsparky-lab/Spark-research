#!/bin/bash
# Part 13b: Ergo 1.1T -> 1.635 bpw (routed experts IQ1_S, the rest Q4_K..Q6_K), imatrix-guided, keep-split.
# usage: quant.sh [--dry-run] <input-first-shard> <output-file>
# env: LLAMA_BIN = llama.cpp build/bin directory (PR #34342 applied), IMATRIX = ergo.imatrix.gguf
set -eu
DRY=""
if [ "${1:-}" = "--dry-run" ]; then DRY="--dry-run"; shift; fi
IN=$1; OUT=$2
B=${LLAMA_BIN:?set LLAMA_BIN}
exec "$B"/llama-quantize $DRY --keep-split --max-buffer-size 3072 --allow-requantize \
  --imatrix "${IMATRIX:?set IMATRIX}" \
  --token-embedding-type q4_k \
  --output-tensor-type q6_k \
  --tensor-type 'ffn_(up|down)_exps=iq1_s' \
  --tensor-type 'ffn_(up|down)_shexp=q4_k' \
  --tensor-type 'attn_qkv=q4_k' \
  --tensor-type 'attn_output=q4_k' \
  --tensor-type 'blk\.0\.ffn_(up|down)\.weight=q5_k' \
  "$IN" "$OUT" IQ1_S 12
