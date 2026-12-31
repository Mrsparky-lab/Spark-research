#!/bin/bash
# p13c: start a llama-server variant on the worker (remote half = p13c-rpc on the peer node).
# Usage: serve.sh <variant> [extra args]   variants: base | dspark | tensor | tensor-dspark
# Stop: systemctl --user stop p13c-serve      Port 18414 (OpenAI API at /v1, alias p13c)
v=${1:-base}; shift
B=${P13C_BIN:-$HOME/p13c/bin}
M=$HOME/p13c/model/Ergo-1.6bpw-IQ1_S-00001-of-00007.gguf
D=$HOME/p13c/out/Ergo-dspark-Q8_0.gguf
common="-m $M --rpc ${PEER_IP:-10.0.0.2}:50052 -ngl 99 -fa on -c ${CTX:-8192} -np 1 --host 127.0.0.1 --port 18414 --alias p13c --jinja --metrics"
envs=""
case $v in
  base)   args="$common -ts 1/1 -lm none" ;;
  dspark) args="$common -ts 1/1 -lm none -ot ^output\.weight=CUDA0 -md $D --spec-type draft-dspark --spec-draft-ngl ${DNGL:-99} -devd ${DDEV:-CUDA0} --no-spec-draft-backend-sampling -ctkd ${DKV:-bf16} -ctvd ${DKV:-bf16} --spec-draft-n-max ${NMAX:-8}" ;;
  tensor) args="$common -sm tensor"; envs="--setenv=P13C_NO_AMAX=1 --setenv=P13C_FFN_SCALE=0.25" ;;
  tensor-dspark) args="$common -sm tensor -md $D --spec-type draft-dspark --spec-draft-ngl ${DNGL:-99} -devd ${DDEV:-CUDA0} --no-spec-draft-backend-sampling -ctkd ${DKV:-bf16} -ctvd ${DKV:-bf16} --spec-draft-n-max ${NMAX:-8}"; envs="--setenv=P13C_NO_AMAX=1 --setenv=P13C_FFN_SCALE=0.25" ;;
  *) echo "unknown variant"; exit 1 ;;
esac
systemctl --user stop p13c-serve 2>/dev/null; systemctl --user reset-failed p13c-serve 2>/dev/null
systemd-run --user --unit=p13c-serve -p CPUWeight=50 --setenv=LD_LIBRARY_PATH=$B --setenv=LLAMA_DFLASH_DEV=${DFLASH_DEV:-0} ${XENV:-} $envs $B/llama-server $args "$@"
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:18414/health >/dev/null && { echo "ready after $((i*5)) s"; exit 0; }
  systemctl --user is-active -q p13c-serve || { echo "server died"; journalctl --user -u p13c-serve --no-pager | tail -20; exit 1; }
  sleep 5
done; echo timeout; exit 1
