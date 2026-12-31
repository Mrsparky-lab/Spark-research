#!/bin/bash
# p13c: start/stop the remote half on the peer node (run from worker). Usage: rpc-start.sh [start|stop]
R="ssh ${PEER_SSH:-user@peer}"
if [ "${1:-start}" = stop ]; then $R "systemctl --user stop p13c-rpc 2>/dev/null; true"; exit; fi
$R "systemctl --user is-active -q p13c-rpc || systemd-run --user --unit=p13c-rpc -p CPUWeight=50 --setenv=LD_LIBRARY_PATH=$HOME/p13c/bin $HOME/p13c/bin/ggml-rpc-server -H ${PEER_IP:-10.0.0.2} -p 50052 -d CUDA0 -c"
sleep 3; $R "systemctl --user is-active p13c-rpc; journalctl --user -u p13c-rpc --no-pager | tail -4"
