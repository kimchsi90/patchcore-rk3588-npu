#!/bin/bash
# Probe the RKNN compiler crash: convert one fused ONNX with several settings and report OK/FAILED per case.
# Usage: crash_probe.sh <onnx> <out_dir> <own_calib> <other_calib>
PY=@@WSL_RKNN_PYTHON@@
ONNX=$1; OUT=$2; OWN=$3; OTHER=$4
mkdir -p "$OUT"
run() {
  local label=$1 mode=$2 calib=$3 algo=$4 f="$OUT/probe_$5.rknn"
  rm -f "$f"
  $PY -I @@ROOT_WSL@@/rknn/convert_algo.py "$ONNX" "$f" "$mode" "$calib" "$algo" > "$OUT/probe_$5.log" 2>&1
  local rc=$?
  if [ -f "$f" ]; then echo "OK      rc=$rc  $label"; else echo "FAILED  rc=$rc  $label"; fi
  rm -f "$f"
}
run "fp16, no quantization"            fp16 "$OWN"   normal 1
run "int8, other category calibration" int8 "$OTHER" normal 2
run "int8, own calibration"            int8 "$OWN"   normal 3
