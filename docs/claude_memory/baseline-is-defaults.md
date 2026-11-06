---
name: baseline-is-defaults
description: How the user wants baseline and optimizations defined in the NPU PatchCore benchmark
metadata:
  node_type: memory
  type: feedback
  originSessionId: b244024d-7ac7-4671-aa57-0742f96ed1e7
  modified: 2026-10-27T03:58:56.944Z
---

Baseline means the library defaults, nothing tuned: the complete anomalib model, default RKNN toolkit conversion (fp16), anomalib's own preprocessing (torchvision resize), score, anomaly map and AUROC class, torch default threads, one process, NPU core auto. Pinned NPU/DDR frequencies and the fan are the fixed environment for every measurement, not an optimization.

Anything that differs from the baseline is an optimization item with its own accuracy and speed numbers under identical conditions. If a replacement gives the same result and is faster or uses less memory (e.g. OpenCV anomaly map, same output within 1e-5), it is applied as an optimization and the user is told. If the result is not identical (e.g. OpenCV resize is a different algorithm than torchvision antialias), it is not claimed as an equivalent optimization.

**Why:** I earlier split the model into backbone-on-NPU and kNN-on-CPU, used my own evaluation code and my own resize in the speed test, and called that the baseline. The user pointed out that it was a self-made setup and that the baseline speedup was therefore not meaningful.

**How to apply:** Before measuring anything called baseline, list every default (model, conversion options, preprocessing, metric code, runtime and library versions) and use exactly those. Keep accuracy inputs and speed inputs the same. Report each deviation as an optimization row.
