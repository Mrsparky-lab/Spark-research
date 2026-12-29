#!/bin/bash
# NVMe random-read latency, READ-ONLY on the raw device (fio --readonly). Needs sudo, fio and nvme-cli.
# Usage: ./nvme_lat.sh <label, e.g. apst-on> <outdir> [device, default /dev/nvme0n1]
# Run on an idle machine: other disk activity hides or inflates the idle-gap effect.
set -u
L=$1; O=$2; D=${3:-/dev/nvme0n1}; mkdir -p "$O"
CTRL=${D%n1}
common="--filename=$D --readonly --direct=1 --ioengine=psync --rw=randread --bs=4k --group_reporting --output-format=json"
echo "[$L] APST feature: $(sudo nvme get-feature $CTRL -f 0x0c 2>&1 | head -1)"
summ(){ python3 -I -c "import json,sys;j=json.load(open(sys.argv[1]))['jobs'][0]['read'];c=j['clat_ns'];p=c.get('percentile',{});print(f'gap {sys.argv[2]:>5} ms: n={j[\"total_ios\"]} mean={c[\"mean\"]/1e3:.0f}us max={c[\"max\"]/1e3:.0f}us p50={p.get(\"50.000000\",0)/1e3:.0f}us')" "$1" "$2"; }
# Idle-gap test: one 4 KiB read after each idle gap (fio thinktime between IOs)
for gap_ms in 30 200 500 1000 3000 5000; do
  n=$(( gap_ms>=3000 ? 8 : 20 ))
  sudo fio --name=gap$gap_ms $common --iodepth=1 --thinktime=$((gap_ms*1000)) --thinktime_blocks=1 --number_ios=$n \
     --output="$O/$L-gap${gap_ms}.json" >/dev/null 2>&1
  summ "$O/$L-gap${gap_ms}.json" $gap_ms
done
# 30 s idle, then a single read (x3)
for i in 1 2 3; do sleep 30; sudo fio --name=idle30 $common --iodepth=1 --number_ios=1 --output="$O/$L-idle30-$i.json" >/dev/null 2>&1
  python3 -I -c "import json,sys;c=json.load(open(sys.argv[1]))['jobs'][0]['read']['clat_ns'];print(f'after 30 s idle #{sys.argv[2]}: {c[\"max\"]/1e3:.0f} us')" "$O/$L-idle30-$i.json" $i
done
# Steady state: QD1 psync and QD32 io_uring, 4 KiB and 16 KiB, 10 s each
for bs in 4k 16k; do
 sudo fio --name=qd1 --filename=$D --readonly --direct=1 --ioengine=psync --rw=randread --bs=$bs --runtime=10 --time_based --output-format=json --output="$O/$L-qd1-$bs.json" >/dev/null 2>&1
 sudo fio --name=qd32 --filename=$D --readonly --direct=1 --ioengine=io_uring --iodepth=32 --rw=randread --bs=$bs --runtime=10 --time_based --output-format=json --output="$O/$L-qd32-$bs.json" >/dev/null 2>&1
 for q in qd1 qd32; do python3 -I -c "import json,sys;j=json.load(open(sys.argv[1]))['jobs'][0]['read'];c=j['clat_ns'];p=c['percentile'];print(f'{sys.argv[2]} {sys.argv[3]}: {j[\"iops\"]:.0f} IOPS {j[\"bw\"]/1024:.0f} MiB/s mean={c[\"mean\"]/1e3:.1f}us p99={p[\"99.000000\"]/1e3:.0f}us p99.9={p[\"99.900000\"]/1e3:.0f}us')" "$O/$L-$q-$bs.json" $q $bs; done
done
