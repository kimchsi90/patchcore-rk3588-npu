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
  out=$(eval "$3" 2>&1 | grep -oE 'fps= *[0-9.]+|total_ms=[0-9.]+' | head -1 | tr -d ' ')
  kill "$SAMP" 2>/dev/null; wait "$SAMP" 2>/dev/null
  st=$(awk 'NR==1{a=$1;b=$2;t=$3;p=$4} {if($1<a)a=$1; if($2<b)b=$2; if($3>t)t=$3; if($4>p)p=$4} END{printf "npu_min=%d ddr_min=%d tmax=%dC fan_on=%s n=%d", a/1000000, b/1000000, t, p, NR}' "$HOME/npu_test/.samples")
  log "$1 gov=$2 $out $st cool=$(cat /sys/class/thermal/cooling_device5/cur_state) npu_gov=$(cat /sys/class/devfreq/fdab0000.npu/governor) ddr_gov=$(cat /sys/class/devfreq/dmc/governor) cpu0_gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) cpu4_gov=$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor)"
}

# Measurement policy (user, 2026-10-28): speed of the optimized configuration is measured with the CPU governor pinned to performance and the fan on;
# the baseline keeps the default governor policy (ondemand). The ondemand rows of the optimized models are only for reference.

# A) baseline (anomalib default export), bottle: per-image time with the default policy (ondemand) and, for reference, performance
cd "$HOME/npu_test/full2" || exit 1
for r in 1 2 3; do
  for g in ondemand performance; do
    run "A baseline bottle r$r" "$g" "~/venvs/py312/bin/python bench_full_model2.py bottle/anomalib_default_fp16.rknn bottle/orig.png 256 20"
  done
done

# B) C pipeline, every category: ondemand (reference), performance, performance + big cores only (the pinning is an optimization item)
cd "$HOME/npu_test/c_api" || exit 1
while read -r c w h m; do
  cmd="./patchcore_rt bench ../fused_224/$c/$m ../raw/$c.rgb $w $h 224 2 1500 share"
  for r in 1 2; do
    run "B $c ondemand r$r" ondemand "$cmd"
    run "B $c perf r$r" performance "$cmd"
    run "B $c perf_big r$r" performance "taskset -c 4-7 $cmd"
  done
done < "$HOME/npu_test/session_cats.txt"

# C) Python 6 processes, every category, performance governor (the python implementation of the final configuration), pill also with ondemand
cd "$HOME/npu_test/fused_224" || exit 1
while read -r c w h m; do
  raw=1; case "$m" in *_c[0-9]*r_*) raw=1 ;; *) raw=0 ;; esac
  cmd="RAWMAX=$raw RESIZE=pillow MAP=cv2 ~/venvs/py312/bin/python bench_stream.py $c/$m $c/orig_good_000.png 224 2"
  for r in 1 2; do
    run "C python $c perf r$r" performance "$cmd"
  done
  [ "$c" = pill ] && for r in 1 2; do run "C python pill ondemand r$r" ondemand "$cmd"; done
done < "$HOME/npu_test/session_cats.txt"
log "all measurements done"
