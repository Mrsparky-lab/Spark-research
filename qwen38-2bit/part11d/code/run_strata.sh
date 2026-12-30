#!/bin/bash
# run_strata.sh NAME PACK SHARD1 HE(he|no) -- engine args...
NAME=$1; PACK=$2; SH1=$3; HE=$4; shift 4; [ "$1" = "--" ] && shift
S=${REPO:-~/p11d/src/Strata}; R=~/p11d/res/$NAME; mkdir -p $R
log(){ echo "$(date +%T) $NAME $*" | tee -a ~/p11d/eval.log; }
python3 -I - "$PACK" "$SH1" "$R" "$@" <<"PY"
import json, sys
pack, sh1, r, *extra = sys.argv[1:]
cfg = {"exe": "out-spark/engine/strata",
       "args": ["--pack", pack, "--native", sh1, "--mmap-experts",
                "--expert-profile", "terminal/data/expert-profile.bin", "--expert-cache", "auto",
                "--prefill", "auto:32768", "--max-context", "16384", "--kv", "int8", *extra],
       "cwd": ".", "tokenizer": pack + "/tokenizer", "model_name": "p11dport",
       "log": r + "/engine.log", "host": "127.0.0.1", "port": 18412}
json.dump(cfg, open(r + "/strata.json", "w"), indent=1)
PY
echo "$(awk "/MemAvailable/{print \$2}" /proc/meminfo)" > $R/mem_before_kb
~/p11d/scripts/memsamp.sh $R/mem.log & SAMP=$!
cd $S
~/p11d/src/Strata/terminal/.venv/bin/python terminal/serve/server.py --engine strata --config $R/strata.json --port 18412 > $R/server.log 2>&1 & SRV=$!
trap "kill $SAMP 2>/dev/null; kill $SRV 2>/dev/null; sleep 5; pkill -f \"out-spark/engine/strata\" 2>/dev/null" EXIT
for i in $(seq 1 240); do curl -sf http://127.0.0.1:18412/v1/models >/dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 5; done
curl -sf http://127.0.0.1:18412/v1/models >/dev/null || { log "server failed"; tail -20 $R/server.log; exit 1; }
# wait until the engine answers
for i in $(seq 1 120); do curl -sf -m 600 http://127.0.0.1:18412/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"p11dport\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4,\"temperature\":0}" >/dev/null && break; sleep 5; done
log "server up, args: $*"
python3 -I ~/p11d/scripts/speed.py --base http://127.0.0.1:18412/v1 --model p11dport --out $R > $R/speed.log 2>&1
log "speed $(tail -1 $R/speed.log)"
if [ "$HE" = he ]; then
  log he start
  python3 -I ~/p11d/scripts/humaneval_run.py --base http://127.0.0.1:18412/v1 --model p11dport --out $R/he --data ~/p11b/evaldata/humaneval.jsonl > $R/he.log 2>&1
  log "he $(tail -1 $R/he.log)"
fi
log done
