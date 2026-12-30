#!/bin/bash
# container: BF16 -> Q6_K base, routed experts Q2_0 (RTN, replaced by GPTQ later), n-gram table Q2_0 (the 2-bit table variant)
S=~/p11c/dl/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf
for i in 1 2 3; do until [ -f ~/p11c/dl/BF16/Qwen4-35B-A3B-BF16-0000$i-of-00003.gguf.ok ]; do sleep 15; done; done
mkdir -p ~/p11c/models/container
echo "$(date +%T) quant start" >> ~/p11c/eval.log
~/p11/src/llama.cpp/build/bin/llama-quantize --keep-split \
  --tensor-type ffn_gate_exps=q2_0 --tensor-type ffn_up_exps=q2_0 --tensor-type ffn_down_exps=q2_0 \
  --tensor-type per_layer_token_embd=q2_0 \
  $S ~/p11c/models/container/Qwen4-35B-A3B-P11C.gguf Q6_K 8 > ~/p11c/models/container/quant.log 2>&1
echo "$(date +%T) quant done rc=$? $(du -sh ~/p11c/models/container | cut -f1)" >> ~/p11c/eval.log
