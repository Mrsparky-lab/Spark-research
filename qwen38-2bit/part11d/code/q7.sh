#!/bin/bash
V1=~/p11d/models/v1/Qwen3.8-Flash-Next-P11-gptq-Q2_0-00001-of-00002.gguf
RT=~/p11d/strata/mtp/rt
MTPA="--spec 4 --spec-min-p 0.5 --mtp $RT --mtp-q4 all --mtp-hnorm stream --conversation-cache-mib 0"
REPO=~/p11d/src/PolyStrata ~/p11d/scripts/run_strata.sh poly-v1-mtp ~/p11d/strata/packs/v1-PolyStrata $V1 he -- $MTPA
REPO=~/p11d/src/relic-up ~/p11d/scripts/run_strata.sh relic-v1-mtp ~/p11d/strata/packs/v1-relic-up $V1 he -- $MTPA
~/p11d/scripts/run_strata.sh strata-v1-mtp-lean2 ~/p11d/strata/packs/v1 $V1 no -- $MTPA
