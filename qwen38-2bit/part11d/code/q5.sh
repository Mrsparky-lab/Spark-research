#!/bin/bash
V1=~/p11d/models/v1/Qwen3.8-Flash-Next-P11-gptq-Q2_0-00001-of-00002.gguf
PK=~/p11d/strata/packs/v1; DF=~/p11d/strata/dflash2/qwen3.8-flash-next-dflash2.q4_0.pack
~/p11d/scripts/run_strata.sh strata-v1-df2 $PK $V1 no -- --draft dflash2 --draft-model $DF --draft-fallback none --spec 6 --draft-conf 0.35
K=~/p11b/keep
~/p11d/scripts/run_llama.sh llama-mixA ~/p11b/src/llama.cpp/build/bin $K/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf no -- --shard $K/Qwen3.8-Flash-Next-P11b-mixA-experts-2.25bpw.gguf
~/p11d/scripts/run_vllm.sh vllm-fp4 no none 0.62
~/p11d/scripts/run_vllm.sh vllm-fp4-mtp he mtp 0.62
