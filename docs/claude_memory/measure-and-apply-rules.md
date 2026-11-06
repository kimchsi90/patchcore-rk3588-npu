---
name: measure-and-apply-rules
description: "User's rules for trusting measurements, calling results identical and applying optimizations in the NPU PatchCore project"
metadata:
  node_type: memory
  type: feedback
  originSessionId: b244024d-7ac7-4671-aa57-0742f96ed1e7
  modified: 2026-10-27T04:05:27.143Z
---

Trust only results that were actually measured. Never state that two things are the same or different from the algorithm alone. Numerical equivalence counts as identical, including rounding-level equality (values off by at most 1 gray level on a tiny share of values, with the numbers stated).

Apply an optimization when it gives the same result with less time, less memory, or lower time/space complexity, even when total FPS stays the same because the NPU is the bottleneck. Reason: once the NPU time is reduced, the CPU work that is hidden now becomes the bottleneck, so CPU-side gains pay off later. Optimizations with a downside (latency, accuracy) are reported with numbers and decided together with the user.

**Why:** I said OpenCV resize "differs" without measuring (measured later: mean 0.85 gray levels, max 31, so it really differs) and that Pillow would be the same (measured: mean 0.001, max 1). The user corrected that only measured results count and gave the equivalence and complexity rules on 2026-10-27.

**How to apply:** Measure first, state the numbers, mark everything else [Reasoned] or [Unknown]. The full rule list is in E:\npu_test\GUIDELINES.md, see also [[baseline-is-defaults]].
