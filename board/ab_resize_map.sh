#!/bin/bash
# bottle 224, final model (ReduceMax, INT8 mmse), 2 processes per core. Alternates the variants 3 times.
cd ~/npu_test/fused_224 || exit 1
PY=~/venvs/py312/bin/python
M=bottle/fused_random384_c0.01_rmax_int8_mmse.rknn
run() { RESIZE=$1 MAP=$2 $PY bench_stream.py $M bottle/orig_good_000.png 224 2 2>&1 | grep -E "^procs|ABORT|ERROR|Traceback|Error" | sed "s/^/$1+$2 /"; }
for round in 1 2 3; do
  run torchvision torch
  run cv2 torch
  run torchvision cv2
  run cv2 cv2
  run torchvision none
done
