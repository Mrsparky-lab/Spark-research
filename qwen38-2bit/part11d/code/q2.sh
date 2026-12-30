#!/bin/bash
V1=~/p11d/models/v1/Qwen3.8-Flash-Next-P11-gptq-Q2_0-00001-of-00002.gguf
PK=~/p11d/strata/packs/v1; RT=~/p11d/strata/mtp/rt
~/p11d/scripts/run_strata.sh strata-v1 $PK $V1 no -- --lookup-max-t 0
~/p11d/scripts/run_strata.sh strata-v1-mtp $PK $V1 he -- --spec 4 --spec-min-p 0.5 --mtp $RT --mtp-q4 all --mtp-hnorm stream
~/p11d/scripts/run_llama.sh llama-v1-mtp ~/p11b/src/llama.cpp/build/bin $V1 no -- -md ~/p11d/models/mtp/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2
