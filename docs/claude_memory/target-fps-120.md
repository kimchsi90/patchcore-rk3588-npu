---
name: target-fps-120
description: "The inspection line needs 120 FPS; the optimized PatchCore runs at about 200 FPS, so speed headroom is spent on accuracy"
metadata:
  node_type: memory
  type: project
  originSessionId: 7615709e-e92d-44e7-8442-cba3ccd61e01
  modified: 2026-10-29T04:50:08.621Z
---

Target throughput is 120 FPS (user, 2026-10-29). The final configuration measures AD 201.2 FPS and LOCO 191.4 FPS, about 1.6 to 1.7 times the target (8.3 ms per image allowed, about 5 ms used).

**Why:** the headroom is meant to buy accuracy. Trade speed for accuracy (larger coreset ratio, larger projection dimension, `normal` instead of `mmse` where it helps) as long as the result stays above 120 FPS.

**How to apply:** when choosing a per-category configuration, pick the most accurate one that still measures at least 120 FPS under the speed conditions of [[speed-measurement-conditions]]. State the margin to 120 FPS next to every accuracy-for-speed trade. Related: [[measure-and-apply-rules]].
