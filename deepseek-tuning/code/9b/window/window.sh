#!/bin/bash
# p9b window runner: waits until no p5-* unit is active on the worker, then runs each config line of PLAN
# (TAG IMAGE "FLAGS" [ENV=VAL ...]) as boot + measure, then stops DeepSeek and verifies the end state.
# usage: window.sh PLANFILE [REF_FORK]
set -uo pipefail
PLAN=$1
W=$HOME/p9b/win; O=$W/out; L=$O/window.log; mkdir -p $O
C=$ENGINE_CACHE/cache-<pack>
log() { echo "[$(date +%T)] $*" | tee -a $L; }
log "window start, plan $PLAN"
while ssh worker 'systemctl --user list-units "p5-*" --state=active --no-legend | grep -q .'; do
  [ -e $HOME/p9b/STOP_WINDOW ] && { log STOP_WINDOW; exit 3; }
  sleep 60
done
log "worker free of p5 units"
while IFS= read -r line <&3; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  [ -e $HOME/p9b/STOP_WINDOW ] && { log STOP_WINDOW; break; }
  eval "set -- $line"; TAG=$1; IMG=$2; FL=$3; shift 3
  log "== $TAG $IMG flags=[$FL] env=[$*]"
  if [ -e $O/sum-$TAG.json ]; then log "already measured, skip"; continue; fi
  ok=0
  bash $W/boot.sh $TAG $IMG "$FL" "$@"; rc=$?
  if [ $rc = 0 ]; then ok=1; else log "boot $TAG failed rc=$rc"; fi
  [ $rc = 7 ] && { log "prepared sets changed: abort window"; touch $HOME/p9b/STOP_WINDOW; break; }
  [[ $rc =~ ^(3|4|5|6)$ ]] && break
  [ $ok = 1 ] || { echo "{\"tag\":\"$TAG\",\"boot_failed\":true}" > $O/sum-$TAG.json; continue; }
  REF=L; [[ "$TAG" == L* ]] && REF=L
  bash $W/measure.sh $TAG $REF; log "measure $TAG rc=$?"
  # worker thermal: if the worker's SM clock fell below 2300 MHz during the timing, repeat the timing once
  wmin=$(python3 -I -c "import json;print(json.load(open('$O/sum-$TAG.json')).get('clocks',{}).get('worker_min') or 9999)" 2>/dev/null || echo 9999)
  if [ "${wmin:-9999}" -lt 2300 ] && [ ! -e $O/sum-$TAG-r2.json ]; then
    log "worker clock dipped to $wmin MHz: repeating timing of $TAG after 60 s"
    mv $O/sum-$TAG.json $O/sum-$TAG-throttled.json; sleep 60
    bash $W/measure.sh $TAG $REF; cp $O/sum-$TAG.json $O/sum-$TAG-r2.json
  fi
done 3< $PLAN
log "stopping DeepSeek (end state OFF)"
bash $ENGINE_HOME/stop.sh >> $L 2>&1
sudo find $C/p9b -maxdepth 1 -type f -regex '.*/[A-Z0-9_]+' -delete; ssh worker "sudo find $C/p9b -maxdepth 1 -type f -regex '.*/[A-Z0-9_]+' -delete"
log "end: head containers=[$(docker ps --format '{{.Names}}' | grep engine | tr '\n' ' ')] worker=[$(ssh worker "docker ps --format '{{.Names}}'" | grep engine | tr '\n' ' ')] proxy=$(systemctl --user is-active engine-ondemand)"
log "end: prepared head=[$(ls -1 $ENGINE_CACHE/prepared-<pack> | tr '\n' ' ')] worker=[$(ssh worker ls -1 $ENGINE_CACHE/prepared-<pack> | tr '\n' ' ')]"
log "WINDOW DONE"
