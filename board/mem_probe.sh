#!/bin/bash
# Runtime memory of a running configuration: system-wide used memory (MemTotal - MemAvailable, caches dropped first), dma-buf total and the summed process RSS.
# The maximum over the run is reported (sampled every second). No fan needed (short, low load).
# Usage (board): bash mem_probe.sh
cd "$HOME/npu_test" || exit 1
PY=~/venvs/py312/bin/python
used() { awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{printf "%d", (t-a)/1024}' /proc/meminfo; }
dma() { sudo cat /sys/kernel/debug/dma_buf/bufinfo 2>/dev/null | awk '/^Total/{v=$4} END{printf "%.0f", v/1048576}'; }
rss_sum() { ps -eo rss,args | grep -E "mem_hold[.]py|bench_stream[.]py|patchcore_rt_pin2 bench" | grep -v grep | grep -v "bash -c" | awk '{s+=$1} END{printf "%d", s/1024}'; }
probe() {   # $1 label, $2 working dir, $3 expected processes count pattern, rest: launch commands separated by '|'
  label=$1; dir=$2; shift 2
  sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; sleep 3
  u0=$(used); d0=$(dma); umax=0; dmax=0; rmax=0
  IFS='|' read -ra cmds <<< "$*"
  pids=()
  for c in "${cmds[@]}"; do ( cd "$dir" && eval "$c" ) > /dev/null 2>&1 < /dev/null & pids+=($!); done
  for t in $(seq 1 45); do
    sleep 1
    alive=0; for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ $t -ge 8 ] || continue
    [ $alive -eq 1 ] || break
    u=$(used); d=$(dma); r=$(rss_sum)
    [ "$u" -gt "$umax" ] && umax=$u; [ "$d" -gt "$dmax" ] && dmax=$d; [ "$r" -gt "$rmax" ] && rmax=$r
  done
  pkill -f "mem_hold.py|bench_stream.py|patchcore_rt_pin2 bench"; sleep 4
  echo "$label used_delta_MB=$((umax - u0)) dmabuf_delta_MB=$((dmax - d0)) rss_sum_MB=$rmax idle_used_MB=$u0 samples_until_t=$t"
}
H=$HOME/npu_test
BASE=$H/mem/anomalib_default_fp16.rknn
OPT=$H/fused_224/bottle/fused_random384_c0.01_rmax_pf_c420r_int8_mmse.rknn
G256=$H/cand/bottle/g256mmse_fused_random384_c0.01_rmax_pf_c420r_int8_mmse.rknn
probe "baseline_py_1proc_fp16_b2" $H "$PY mem_hold.py $BASE 2,256,256,3,f32 auto 60"
OPTP="$PY mem_hold.py $OPT 1,224,224,3,u8"
probe "opt224_py_6proc" $H "$OPTP 0 60|$OPTP 0 60|$OPTP 1 60|$OPTP 1 60|$OPTP 2 60|$OPTP 2 60"
probe "opt224_C_1proc_6threads" $H/c_api "./patchcore_rt_pin2 bench $OPT ../raw/bottle.rgb 900 900 224 2 60000 share"
probe "opt256_C_1proc_6threads" $H/c_api "./patchcore_rt_pin2 bench $G256 ../raw/bottle.rgb 900 900 256 2 60000 share"
echo "mem probe done"
