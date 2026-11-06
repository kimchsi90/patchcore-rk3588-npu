---
name: rknn-argmin-int16-index-overflow
description: "RKNN keeps ArgMin/TopK indices as int16 - memory banks above 32767 rows give wrong neighbours in anomalib's default export on the NPU; also one-off broken conversions"
metadata:
  node_type: memory
  type: reference
  originSessionId: b244024d-7ac7-4671-aa57-0742f96ed1e7
  modified: 2026-10-28T03:41:49.710Z
---

On RK3588 (runtime 2.5.0, toolkit 2.5.0, fp16 default conversion) the NPU treats the results of `ArgMin` / `TopK` as **int16**. A PatchCore memory bank with more than 32,767 rows (index >= 32768 wraps negative; e.g. CPU 37043 -> NPU -28493) makes anomalib's default export gather the wrong bank row, so the neighbour reweighting factor of the image score collapses (1.0000 -> 0.0669). Patch scores and the anomaly map stay correct: **image AUROC drops, pixel AUROC does not.** Measured on pushpins (38,092 rows): -0.048; screw_bag -0.034; the 13 categories with smaller banks are within 0.0012 of the CPU reference. A bank of exactly 32,768 rows (screw) is fine because the largest index is 32,767.

Also seen once: the first baseline model of grid had every output 1.0. Cause found 2026-10-29: it was converted with convert.py (ImageNet mean/std inside the RKNN model) by a WSL process that survived the kill of the Windows-side script, and the new script skipped the existing file. It is not a random compiler failure; 8 repeated default conversions were all fine. After changing a conversion script, delete the old outputs and check the `mean` field of the .rknn (baseline must show `[0]`).

**How to apply:** when a baseline from anomalib's default export looks too low on a large-bank category, compare with the CPU (onnxruntime) result of the same ONNX before blaming the model. The final design of this project avoids ArgMin/TopK (Conv split + Max tree, host takes the channel maximum). Related: ReduceMax is a CPU op on RK3588, see [[npu-fallback-audit-first]]; method of finding causes, see [[verify-cause-before-costly-actions]].
