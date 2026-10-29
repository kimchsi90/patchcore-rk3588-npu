#!/bin/bash
# Speed measurements that need the fan, run on the board inside the allowed fan window.
# Usage (on the board): nohup setsid bash fan_session.sh "2026-10-28 11:30" "2026-10-28 23:00" > ~/npu_test/session.out 2>&1 &
#   arguments are UTC times (the board clock is UTC; 12:00 UTC = 21:00 KST, 23:00 UTC = 08:00 KST)
# The fan is GPIO44 (gpiochip1 line 12): fan.sh on/off keeps the level with a gpioset process (0 = on, 1 = off). pwm1 and the sysfs export do not work (see fan.sh).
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
  sudo bash "$HOME/npu_test/fan.sh" off
  log "session ended, fan off, governors restored"
}
KEEPER=0
trap cleanup EXIT

while [ "$(now)" -lt "$START" ]; do sleep 30; done
log "session start"
# fan keeper: full speed, hard stop at 85 C or at the end of the window
( while true; do
    pgrep -f "gpioset .*12=0" > /dev/null || sudo bash "$HOME/npu_test/fan.sh" on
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
  ( while true; do echo "$(cat /sys/class/devfreq/fdab0000.npu/cur_freq) $(cat /sys/class/devfreq/dmc/cur_freq) $(temp) $(pgrep -a gpioset | grep -c "12=0")" >> "$HOME/npu_test/.samples"; sleep 0.5; done ) &
  SAMP=$!
  out=$(eval "$3" 2>&1 < /dev/null | grep -oE 'fps= *[0-9.]+|total_ms=[0-9.]+' | head -1 | tr -d ' ')
  kill "$SAMP" 2>/dev/null; wait "$SAMP" 2>/dev/null
  st=$(awk 'NR==1{a=$1;b=$2;t=$3;p=$4} {if($1<a)a=$1; if($2<b)b=$2; if($3>t)t=$3; if($4>p)p=$4} END{printf "npu_min=%d ddr_min=%d tmax=%dC fan_on=%s n=%d", a/1000000, b/1000000, t, p, NR}' "$HOME/npu_test/.samples")
  log "$1 gov=$2 $out $st cool=$(cat /sys/class/thermal/cooling_device5/cur_state) npu_gov=$(cat /sys/class/devfreq/fdab0000.npu/governor) ddr_gov=$(cat /sys/class/devfreq/dmc/governor) cpu0_gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) cpu4_gov=$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor)"
}

# Speed session of 2026-10-29: the C pipeline pins itself to the big cores (PIN_CPUS default 4-7), no taskset.
# Per category (one line of session_cats.txt = 1% model, one of session_cats2.txt = 2% model):
#   1% model: performance x2, ondemand x1          (reference in the same session)
#   2% model: performance x2, ondemand x1          (cost of the larger memory bank)
#   1% model with TOPK=10: performance x1          (cost of the top-k image score)
#   1% model with MAP_SIGMA=8: performance x1      (cost of the larger blur kernel, 65 taps instead of 33)
cd "$HOME/npu_test/c_api" || exit 1
paste -d' ' "$HOME/npu_test/session_cats.txt" "$HOME/npu_test/session_cats2.txt" | while read -r cn w h m1 c2 w2 h2 m1b m2; do
  b1="./patchcore_rt_pin2 bench ../fused_224/$cn/$m1 ../raw/$cn.rgb $w $h 224 2 1500 share"
  b2="./patchcore_rt_pin2 bench ../fused_224/$cn/$m2 ../raw/$cn.rgb $w $h 224 2 1500 share"
  run "S $cn 1pct perf r1" performance "$b1"
  run "S $cn 2pct perf r1" performance "$b2"
  run "S $cn 1pct perf r2" performance "$b1"
  run "S $cn 2pct perf r2" performance "$b2"
  run "S $cn 1pct ondemand r1" ondemand "$b1"
  run "S $cn 2pct ondemand r1" ondemand "$b2"
  run "S $cn 1pct topk10 perf r1" performance "TOPK=10 $b1"
  run "S $cn 1pct sigma8 perf r1" performance "MAP_SIGMA=8 $b1"
done
log "all measurements done"
