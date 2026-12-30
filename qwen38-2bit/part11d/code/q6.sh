#!/bin/bash
B=~/p11b/src/llama.cpp/build/bin
IQ=~/p11d/models/iq2xs/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf
V1=~/p11d/models/v1/Qwen3.8-Flash-Next-P11-gptq-Q2_0-00001-of-00002.gguf
MTPG=~/p11d/models/mtp/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
RT=~/p11d/strata/mtp/rt; DF=~/p11d/strata/dflash2/qwen3.8-flash-next-dflash2.q4_0.pack
MTPA="--spec 4 --spec-min-p 0.5 --mtp $RT --mtp-q4 all --mtp-hnorm stream"
DFA="--draft dflash2 --draft-model $DF --draft-fallback none --spec 6 --draft-conf 0.35"
~/p11d/scripts/run_llama.sh llama-iq2xs $B $IQ no
~/p11d/scripts/run_llama.sh llama-iq2xs-mtp $B $IQ no -- -md $MTPG --spec-type draft-mtp --spec-draft-n-max 2
~/p11d/scripts/run_strata.sh strata-iq2xs-mtp ~/p11d/strata/packs/iq2xs $IQ he -- $MTPA
~/p11d/scripts/run_strata.sh strata-iq2xs-df2 ~/p11d/strata/packs/iq2xs $IQ no -- $DFA
~/p11d/scripts/run_strata.sh strata-v1-df2-he ~/p11d/strata/packs/v1 $V1 he -- $DFA
REPO=~/p11d/src/relic-up ~/p11d/scripts/run_strata.sh relic-v1-mtp ~/p11d/strata/packs/v1-relic-up $V1 he -- $MTPA
REPO=~/p11d/src/PolyStrata ~/p11d/scripts/run_strata.sh poly-v1-mtp ~/p11d/strata/packs/v1-PolyStrata $V1 he -- $MTPA
~/p11d/scripts/run_strata.sh strata-v1-mtp-lean ~/p11d/strata/packs/v1 $V1 no -- $MTPA --conversation-cache-mib 0
