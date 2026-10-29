#!/bin/bash
# Speed measurements that need the fan, run on the board inside the allowed fan window.
# Usage (on the board): nohup setsid bash fan_session.sh "2026-10-28 11:30" "2026-10-28 23:00" > ~/npu_test/session.out 2>&1 &
#   arguments are UTC times (the board clock is UTC; 12:00 UTC = 21:00 KST, 23:00 UTC = 08:00 KST)
# The fan is GPIO44: exported = low = fan on (kernel 6.1 ignores writes afterwards); unexport = off. pwm1 has no effect (measured 2026-10-28).
# The script waits for the start time, keeps the fan on (GPIO44 exported, re-checked every 2 s),
# stops everything at the end time or at 85 C, and switches the fan off and restores the frequency governors when it ends.
# Results: ~/npu_test/session.log (one line per run).  Needs ~/npu_test/session_cats.txt: "category W H model_file" per line.
set -u
START=$(date -u -d "$1" +%s); END=$(date -u -d "$2" +%s)
LOG=$HOME/npu_test/session.log
G=/sys/class/gpio
now() { date -u +%s; }
temp() { echo $(( $(cat /sys/class/thermal/thermal_zone0/temp) / 1000 )); }
log() { echo "$(date -u +%H:%M:%S) $*" >> "$LOG"; }
setgov() { for cp in /sys/devices/system/cpu/cpu[0-7]; do echo "$1" | sudo tee "$cp/cpufreq/scaling_governor" > /dev/null; done; }
cleanup() {
  kill "$KEEPER" 2>/dev/null
  for p in $(pgrep -x patchcore_rt); do kill -9 "$p"; done
  setgov ondemand; sudo bash "$HOME/npu_test/npu_perf.sh" restore > /dev/null
  [ -d $G/gpio44 ] && echo 44 | sudo tee $G/unexport > /dev/null
  log "session ended, fan off, governors restored"
}
KEEPER=0
trap cleanup EXIT

while [ "$(now)" -lt "$START" ]; do sleep 30; done
log "session start"
# fan keeper: full speed, hard stop at 85 C or at the end of the window
( while true; do
    [ -d $G/gpio44 ] || { echo 44 | sudo tee $G/export > /dev/null; echo out | sudo tee $G/gpio44/direction > /dev/null; echo 0 | sudo tee $G/gpio44/value > /dev/null; }
    if [ "$(temp)" -ge 85 ]; then log "ABORT: $(temp) C"; for p in $(pgrep -x patchcore_rt); do kill -9 "$p"; done; fi
    if [ "$(now)" -ge "$END" ]; then log "END of the window"; for p in $(pgrep -x patchcore_rt); do kill -9 "$p"; done; pkill -f "bench_full_model2|bench_stream" ; break; fi
    sleep 2
  done ) &
KEEPER=$!
sudo bash "$HOME/npu_test/npu_perf.sh" perf > /dev/null
until [ "$(temp)" -le 55 ]; do
  [ "$(now)" -ge "$END" ] && exit 0                 # never wait past the window
  sleep 5
done

# one measurement; $1 label, $2 governor, $3 command.
# Every run logs the state that decides whether the number is valid: the minimum NPU/DDR frequency seen during the run (sampled every 0.5 s;
# NPU < 1000 MHz = thermal limiting), the maximum temperature, the GPIO44 value at the end, and the governors in effect.
run() {
  [ "$(now)" -ge "$END" ] && return
  until [ "$(temp)" -le 55 ]; do [ "$(now)" -ge "$END" ] && return; sleep 5; done   # start every run from the same temperature
  setgov "$2"
  : > "$HOME/npu_test/.samples"
  ( while true; do echo "$(cat /sys/class/devfreq/fdab0000.npu/cur_freq) $(cat /sys/class/devfreq/dmc/cur_freq) $(temp) $(cat $G/gpio44/value 2>/dev/null || echo x)" >> "$HOME/npu_test/.samples"; sleep 0.5; done ) &
  SAMP=$!
  out=$(eval "$3" 2>&1 | grep -oE 'fps= *[0-9.]+|total_ms=[0-9.]+' | head -1 | tr -d ' ')
  kill "$SAMP" 2>/dev/null; wait "$SAMP" 2>/dev/null
  st=$(awk 'NR==1{a=$1;b=$2;t=$3;p=$4} {if($1<a)a=$1; if($2<b)b=$2; if($3>t)t=$3; if($4>p)p=$4} END{printf "npu_min=%d ddr_min=%d tmax=%dC gpio_max=%s n=%d", a/1000000, b/1000000, t, p, NR}' "$HOME/npu_test/.samples")
  log "$1 gov=$2 $out $st cool=$(cat /sys/class/thermal/cooling_device5/cur_state) npu_gov=$(cat /sys/class/devfreq/fdab0000.npu/governor) ddr_gov=$(cat /sys/class/devfreq/dmc/governor) cpu0_gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) cpu4_gov=$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor)"
}

# Pinning check: the C binary pins itself to cores 4-7 (PIN_CPUS), no taskset. Categories: the ones that were unstable without pinning plus two stable ones.
cd "$HOME/npu_test/c_api" || exit 1
for want in bottle pill tile breakfast_box capsule; do
  line=$(grep "^$want " "$HOME/npu_test/session_cats.txt") || continue
  set -- $line; cat=$1; w=$2; h=$3; m=$4
  cmd="./patchcore_rt_pin bench ../fused_224/$cat/$m ../raw/$cat.rgb $w $h 224 2 1500 share"
  for r in 1 2 3; do
    run "P $cat pin ondemand r$r" ondemand "$cmd"
    run "P $cat pin perf r$r" performance "$cmd"
  done
done
log "all measurements done"
