#!/bin/bash
# chain 3: build table variants around our GPTQ core and evaluate each on this one Spark
until grep -q "chain_gptq done" ~/p11c/eval.log; do sleep 20; done
P=~/.venvs/moe-study/bin/python; S=~/p11c/scripts; M=~/p11c/models; T=~/p11c/tables; DL=~/p11c/dl
G1=$(ls $M/gptq/*00001-of-00003.gguf); G2=$(ls $M/gptq/*00002-of-00003.gguf)
mk(){ # name table_file
  d=$M/v-$1; mkdir -p $d; ln -sf $(readlink -f $G1) $d/Qwen4-P11C-$1-00001-of-00003.gguf; ln -sf $(readlink -f $G2) $d/Qwen4-P11C-$1-00002-of-00003.gguf
  ln -sf $2 $d/Qwen4-P11C-$1-00003-of-00003.gguf; }
[ -f $T/table-iq4nl.gguf ] || cp $DL/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf $T/table-iq4nl.gguf
$P -I $S/restamp.py $T/table-iq4nl.gguf 3 3 >> ~/p11c/eval.log
$P -I $S/restamp.py $DL/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file 3 3 >> ~/p11c/eval.log
$P -I $S/restamp.py $DL/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file 3 3 >> ~/p11c/eval.log
mk bf16 $DL/BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf
mk q8_0 $DL/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
mk q5_1 $DL/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
mk iq4nl $T/table-iq4nl.gguf
mk q4_0 $T/table-q4_0.gguf
mk e3 $T/table-e3.gguf
mk q2_0 $(readlink -f $M/gptq/*00003-of-00003.gguf)
mkdir -p $M/iq2xxs; ln -sf $DL/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf $M/iq2xxs/; ln -sf $DL/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf $M/iq2xxs/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
export KLD_BASE_NAME=ref-q4kxl
for v in bf16 q2_0 iq4nl e3 q8_0 q5_1 q4_0; do
  bash $S/gpu_wait.sh; bash $S/eval.sh gptq-t$v $M/v-$v/Qwen4-P11C-$v-00001-of-00003.gguf
done
bash $S/gpu_wait.sh; bash $S/eval.sh unsloth-iq2xxs $M/iq2xxs/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
mkdir -p $M/rtn-v; for i in 1 2; do ln -sf $(readlink -f $M/rtn/*0000$i-of-00003.gguf) $M/rtn-v/Qwen4-P11C-rtn-0000$i-of-00003.gguf; done; ln -sf $T/table-iq4nl.gguf $M/rtn-v/Qwen4-P11C-rtn-00003-of-00003.gguf
bash $S/gpu_wait.sh; bash $S/eval.sh rtn-tiq4nl $M/rtn-v/Qwen4-P11C-rtn-00001-of-00003.gguf ppl,kld,code,bench
bash $S/gpu_wait.sh; KLD_BASE_NAME=none bash $S/eval.sh ref-q4kxl-mem $DL/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf bench,mem
echo "$(date +%T) chain_eval done" >> ~/p11c/eval.log
