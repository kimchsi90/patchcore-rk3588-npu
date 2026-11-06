---
name: npu-fallback-audit-first
description: "For NPU optimization, first audit which ops fall back to CPU and replace them with NPU-supported ops; then measure per category because NPU/CPU balance differs"
metadata:
  node_type: memory
  type: feedback
  originSessionId: b244024d-7ac7-4671-aa57-0742f96ed1e7
  modified: 2026-10-27T22:46:26.598Z
---

When optimizing a model for the Rockchip NPU, start by finding every operator that is not supported on the NPU (profile `Target=CPU`, operator-support PDF) and every CPU stage of the whole pipeline, then replace or relocate them and run experiments. The user called this "the most important" part (2026-10-28).

**Why:** On RK3588, `ReduceMax` is a CPU operator and cost about 16 ms per frame inside the runtime. Replacing it was the largest speed-up of the project (screw 135 -> 183.5 FPS, mean +18% over rmax_pf), after earlier work had treated the pipeline as simply "NPU bound".

**How to apply:**
- Do not assume "all on the NPU" is best: measure NPU core load (`/sys/kernel/debug/rknpu/load`) and CPU use first. NPU-bound categories got slower when more ops moved to the NPU; CPU-bound ones got faster. The best design was in between (Conv split + Max tree on the NPU, last channel maximum on the host) and the split depth was picked per category by measurement.
- Verify numerical equality in fp32 (`export/check_equal_onnx.py`) before judging INT8 effects.
- Identify graph nodes by position or output name, never by `id()` of protobuf objects.

See [[measure-and-apply-rules]] and [[verify-cause-before-costly-actions]].
