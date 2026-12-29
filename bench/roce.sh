#!/bin/bash
# RoCE latency/bandwidth between two directly cabled DGX Sparks with perftest (ib_write_lat, ib_send_lat, ib_write_bw).
# Run from a third machine (or node B) that can ssh to both nodes.
#
#   SERVER=user@node-a  CLIENT=user@node-b  SERVER_OOB=<address of node A reachable from node B for the TCP handshake> ./roce.sh
#
# perftest exchanges QP info over TCP to SERVER_OOB; the RDMA traffic itself uses the named device and GID index 3
# (RoCEv2/IPv4 on our units - check yours with `show_gids`). Our run used a management network for the TCP handshake
# because the host firewall blocked TCP on the direct-link subnet.
# Core 9 = Cortex-X925, core 2 = Cortex-A725 on our units (lscpu -e).
set -u
: "${SERVER:?}" "${CLIENT:?}" "${SERVER_OOB:?}"
OUT=${OUT:-roce-results}
DEV1=${DEV1:-rocep1s0f1}; DEV2=${DEV2:-roceP2p1s0f1}; GID=${GID:-3}
S="ssh -o BatchMode=yes"
$S "$CLIENT" "mkdir -p $OUT"
run(){ # name dev tool pin_server pin_client extra-args
  local name=$1 dev=$2 tool=$3 ps=$4 pc=$5 extra=$6
  local tsS=""; local tsC=""; [ "$ps" != "-" ] && tsS="taskset -c $ps"; [ "$pc" != "-" ] && tsC="taskset -c $pc"
  $S "$SERVER" "pkill -x $tool; sleep 0.3; nohup timeout 100 $tsS $tool -d $dev -x $GID -F $extra > /tmp/roce-srv.log 2>&1 &"
  sleep 1.5
  $S "$CLIENT" "timeout 90 $tsC $tool -d $dev -x $GID -F $extra $SERVER_OOB > $OUT/$name.txt 2>&1; echo '== $name'; grep -E '^ *[0-9]+ ' $OUT/$name.txt | head -30"
  $S "$SERVER" "pkill -x $tool" 2>/dev/null; sleep 0.5
}
# Latency sweep (2 B - 8 MiB), rail 1: both sides pinned to an X925 core, unpinned, pinned to an A725 core; rail 2 pinned X925
run write_lat_r1_pinX925  $DEV1 ib_write_lat 9 9 "-a -n 5000"
run write_lat_r1_unpinned $DEV1 ib_write_lat - - "-a -n 5000"
run write_lat_r1_pinA725  $DEV1 ib_write_lat 2 2 "-a -n 5000"
run write_lat_r2_pinX925  $DEV2 ib_write_lat 9 9 "-a -n 5000"
run send_lat_r1_pinX925   $DEV1 ib_send_lat  9 9 "-a -n 5000"
# Bandwidth per rail, one rail at a time (4 MiB messages, 4 QPs), plus a message-size sweep on rail 1.
# NOTE: the two rails were NOT run concurrently in our data set.
run write_bw_r1       $DEV1 ib_write_bw - - "-s 4194304 -D 5 -q 4 --report_gbits"
run write_bw_r2       $DEV2 ib_write_bw - - "-s 4194304 -D 5 -q 4 --report_gbits"
run write_bw_r1_small $DEV1 ib_write_bw - - "-a -n 2000 --report_gbits"
