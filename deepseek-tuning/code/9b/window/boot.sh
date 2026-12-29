#!/bin/bash
# p9b window: (re)boot DeepSeek for one measurement config. Runs on the head Spark.
# usage: boot.sh TAG IMAGE|live "FLAG1 FLAG2 ..." [ENV=VAL ...]
#   flags: files under <cache>/p9b/ on BOTH Sparks (all others removed first); env: extra start settings
# Fork boots always get PREPARED_WRITE=0. Never edits live files; the live tag is only ever read.
set -uo pipefail
TAG=$1; IMG=$2; FLAGS=$3; shift 3
W=$HOME/p9b/win; mkdir -p $W/out; L=$W/out/boot-$TAG.log
C=$ENGINE_CACHE/cache-<pack>
PREP=$ENGINE_CACHE/prepared-<pack>
LIVE=<live-image>
log() { echo "[$(date +%T)] $*" | tee -a $L; }
[ -e $HOME/p9b/STOP_WINDOW ] && { log "STOP_WINDOW present"; exit 3; }
# the worker's research jobs must be idle
if ssh worker 'systemctl --user list-units "p5-*" --state=active --no-legend | grep -q .'; then log "p5 units active on worker: refusing"; exit 4; fi
[ "$(systemctl --user is-active engine-ondemand)" = inactive ] || { log "on-demand proxy not inactive: refusing"; exit 5; }
# stop whatever runs
if docker ps --format '{{.Names}}' | grep -q engine || ssh worker "docker ps --format '{{.Names}}'" | grep -q engine; then
  log "stopping DeepSeek"; bash $ENGINE_HOME/stop.sh >> $L 2>&1
fi
docker ps --format '{{.Names}}' | grep -q engine && { log "engine still up after stop"; exit 6; }
# flags on both ranks
for h in local worker; do
  R="sudo mkdir -p $C/p9b && sudo find $C/p9b -maxdepth 1 -type f -regex '.*/[A-Z0-9_]+' -delete"
  for f in $FLAGS; do R="$R && sudo touch $C/p9b/$f"; done
  if [ $h = local ]; then bash -c "$R"; else ssh worker "$R"; fi
done
log "flags: local=[$(ls $C/p9b | grep -E '^[A-Z0-9_]+$' | tr '\n' ' ')] worker=[$(ssh worker ls $C/p9b | grep -E '^[A-Z0-9_]+$' | tr '\n' ' ')]"
sets0="$(ls -1 $PREP | sort | tr '\n' ' ')|$(ssh worker ls -1 $PREP | sort | tr '\n' ' ')"
log "prepared before: $sets0"
ENVS=("ENGINE_ACCEPT_LOG=/cache/p9b/accept-$TAG.jsonl")
if [ "$IMG" != live ]; then ENVS+=("IMAGE=$IMG" "PREPARED_WRITE=0"); fi
ENVS+=("$@")
log "start: ${ENVS[*]}"
env "${ENVS[@]}" $ENGINE_HOME/mode ai >> $L 2>&1; rc=$?
log "mode ai rc=$rc"
sets1="$(ls -1 $PREP | sort | tr '\n' ' ')|$(ssh worker ls -1 $PREP | sort | tr '\n' ' ')"
log "prepared after: $sets1"
[ "$sets0" = "$sets1" ] || { log "PREPARED SETS CHANGED"; touch $HOME/p9b/STOP_WINDOW; exit 7; }
[ $rc = 0 ] || exit 8
for h in local worker; do
  q="docker ps --format '{{.Names}} {{.Image}}' | grep engine; for c in \$(docker ps --format '{{.Names}}' | grep engine); do docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' \$c | grep -E 'PREPARED_WRITE|ROCE_CPU|L2PF_PACE|L2PF_MB=|MHC_PROJ_MIN|ACCEPT_LOG'; done"
  if [ $h = local ]; then bash -c "$q"; else ssh worker "$q"; fi | sed "s/^/  $h: /" >> $L
done
want=$([ "$IMG" = live ] && echo $LIVE || echo $IMG)
n=$(docker ps --format '{{.Image}}' | grep -c "^$want$"); m=$(ssh worker "docker ps --format '{{.Image}}'" | grep -c "^$want$")
log "image check $want: head=$n worker=$m"
[ $n -ge 1 ] && [ $m -ge 1 ] || { log "IMAGE MISMATCH"; exit 9; }
docker logs $(docker ps --format "{{.Names}} {{.Image}}" | grep " engine-engine:" | grep -v vision | head -1 | cut -d" " -f1) 2>&1 | grep -E "prepared .*read|built, .* written" | tail -2 >> $L
log "UP $TAG"
