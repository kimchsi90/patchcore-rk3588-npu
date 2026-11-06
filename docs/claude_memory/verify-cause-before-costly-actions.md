---
name: verify-cause-before-costly-actions
description: "Never present a doc-based or inferred cause as certain, and never recommend a costly/destructive step before a cheap discriminating test"
metadata:
  node_type: memory
  type: feedback
  originSessionId: b244024d-7ac7-4671-aa57-0742f96ed1e7
  modified: 2026-10-27T13:48:11.229Z
---

Do not state a cause as [Certain] from a doc recommendation or inference, and do not recommend a costly or hard-to-reverse action (OS reinstall, driver change) until a cheap test has separated the candidate causes.

**Why:** On 2026-10-27 I said the RKNN 2.5.0 perf-mode crash was "probably the 0.9.6 driver" (from a doc line "driver >= 0.9.8 recommended") and recommended reinstalling the board OS. The user did the reinstall. Afterwards a proper test (runtime x kernel/driver grid) showed the crash is a runtime 2.5.0 bug independent of the driver (0.9.6/5.10, 0.9.6/6.1, 0.9.8/6.1 all crash; 2.2-2.3.x fine). Also I had "verified" the 2.5.0 runtime link by checking the file with `strings`, but the loader still resolved to 2.3.0, which invalidated several results and produced a second wrong conclusion.

**How to apply:**
- Before recommending anything costly, run the cheap isolating test first (swap one variable at a time, e.g. LD_LIBRARY_PATH to other runtime versions) and report the result table.
- After changing a library/link/version, verify what is actually *loaded* via the program's own report (e.g. `RKNN Runtime Information, librknnrt version`), not the file on disk.
- Label doc-derived explanations [Reasoned] or [Unknown], not [Certain]; if a later test contradicts an earlier claim, retract it explicitly.
- Do not use RKNN_LOG_LEVEL=4 for diagnosis on runtime 2.5.0 (it crashes rknn_run).

See [[ask-before-design-and-report-blocks]] and [[scripting-pitfalls]].
