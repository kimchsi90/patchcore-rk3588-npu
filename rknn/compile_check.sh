#!/bin/bash
# Compile each given ONNX as fp16 and print OK/FAILED (exit code) per file. Usage: compile_check.sh <onnx> [<onnx> ...]
PY=@@WSL_RKNN_PYTHON@@
for f in "$@"; do
  out="${f%.onnx}_chk.rknn"
  rm -f "$out"
  $PY -I @@ROOT_WSL@@/rknn/convert_algo.py "$f" "$out" fp16 none normal > "${f%.onnx}_chk.log" 2>&1
  rc=$?
  if [ -f "$out" ]; then echo "OK      rc=$rc  $(basename "$f")"; else echo "FAILED  rc=$rc  $(basename "$f")"; fi
  rm -f "$out"
done
