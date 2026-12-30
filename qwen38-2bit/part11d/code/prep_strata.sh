#!/bin/bash
set -e
cd ~/p11d/src/Strata
P=terminal/.venv/bin/python
D=~/p11d/strata
$P -I terminal/tools/iq_pack.py --gguf ~/p11d/models/v1/Qwen3.8-Flash-Next-P11-gptq-Q2_0-00001-of-00002.gguf --out $D/packs/v1 --compat-bf16
echo pack v1 ok
$P -I terminal/tools/mtp_pack.py --src $D/mtp --experts q2_0 --out $D/mtp/mtp-q2_0.gguf
$P -I terminal/tools/mtp_rt.py --gguf $D/mtp/mtp-q2_0.gguf --out $D/mtp/rt
cp terminal/data/draft_vocab.bin $D/mtp/rt/draft_vocab.bin
echo mtp ok
