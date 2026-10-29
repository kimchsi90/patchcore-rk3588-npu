#!/bin/bash
# CPU use of the streaming benchmark while it runs: whole-system busy time per core from /proc/stat, and the benchmark's own FPS.
# Usage: cpu_load.sh <model> <image> <size> [workers per core] [nopost]    (run in ~/npu_test/fused_224, fan on and frequencies pinned by the caller)
# Env: MAP, RESIZE, BATCH as for bench_stream.py. The 5th argument "nopost" skips the CPU post-processing. FRAMES defaults to 3000 so the window is long enough to sample.
set -u
MODEL=$1; IMG=$2; SIZE=$3; WORKERS=${4:-2}
export FRAMES=${FRAMES:-3000}
export RESIZE=${RESIZE:-pillow} MAP=${MAP:-cv2}
PY=$HOME/venvs/py312/bin/python

snap() { awk '/^cpu[0-9]/ {idle=$5+$6; tot=0; for (i=2;i<=NF;i++) tot+=$i; print $1, idle, tot}' /proc/stat; }

$PY bench_stream.py "$MODEL" "$IMG" "$SIZE" "$WORKERS" ${5:-} > /tmp/cpu_load_bench.out 2>&1 &
BP=$!
sleep 15                     # worker start-up and warm-up
snap > /tmp/cpu_a.txt
sleep 10
snap > /tmp/cpu_b.txt
wait $BP
echo "bench: $(grep -E '^procs=' /tmp/cpu_load_bench.out | head -1)"
paste /tmp/cpu_a.txt /tmp/cpu_b.txt | awk '{di=$5-$2; dt=$6-$3; b=100*(1-di/dt); printf "%s busy=%.0f%%\n", $1, b; s+=b; n++} END {printf "mean busy over %d cores = %.0f%%  (= %.2f cores)\n", n, s/n, s/100}'
