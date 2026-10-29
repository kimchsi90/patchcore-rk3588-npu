#!/bin/bash
# NPU per-frame time experiments on the bottle 224 final model (ReduceMax, INT8 normal, batch 2 like the baseline), C benchmark, runtime 2.5.0.
# Runs on the board. Each model: stream FPS (2 processes per core, original 900x900 frame resized in C), two rounds interleaved,
# one profile run (run_duration_us and Total Operator Elapsed), then the SRAM flags.
cd ~/npu_test/c_api || exit 1
MODELS="rmax_b2_int8_normal rmax_pf_b2_int8_normal rmax_rr_b2_int8_normal rmax_cw_b2_int8_normal rmax_co_depth_b2_int8_normal rmax_ms_size_b2_int8_normal rmax_ms_life_b2_int8_normal rmax_ms_peak_b2_int8_normal rmax_ms_best2_b2_int8_normal"
D=../fused_224/bottle/fused_random384_c0.01_
export RAW=bottle_orig.rgb:900:900
echo "=== stream FPS (mode=std, 6 processes)"
for round in 1 2; do
  for m in $MODELS; do
    r=$(timeout 300 ./rknn_bench2 ${D}${m}.rknn std 224 2 300 2>&1 | grep -E "^mode=|failed|cannot")
    echo "round$round $m $r"
  done
done
echo "=== profile, one run on NPU core 0"
for m in $MODELS; do
  out=$(timeout 300 ./rknn_bench2 ${D}${m}.rknn perf 224 2>&1)
  echo "$m $(echo "$out" | grep -E 'run_duration_us' | head -1) | $(echo "$out" | grep -E 'Total Operator Elapsed' | head -1 | tr -s ' ')"
done
echo "=== memory sizes reported by the runtime"
timeout 120 ./rknn_bench2 ${D}rmax_b2_int8_normal.rknn std 224 1 30 2>&1 | grep -E "^mem_size"
echo "=== SRAM flags (INIT_FLAGS 0x800 = ENABLE_SRAM, 0x1800 = ENABLE_SRAM + SHARE_SRAM)"
for f in 0x800 0x1800; do
  echo "INIT_FLAGS=$f"
  INIT_FLAGS=$f timeout 300 ./rknn_bench2 ${D}rmax_b2_int8_normal.rknn std 224 2 300 2>&1 | grep -E "^mode=|^mem_size|failed|cannot|error"
done
