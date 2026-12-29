#!/bin/bash
# usage: dmon.sh start <file> | stop
if [ "$1" = start ]; then nohup nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown,utilization.gpu --format=csv,noheader -lms 500 > "$2" 2>&1 & echo $! > /tmp/gb10-dmon.pid
else kill $(cat /tmp/gb10-dmon.pid) 2>/dev/null; rm -f /tmp/gb10-dmon.pid; fi
