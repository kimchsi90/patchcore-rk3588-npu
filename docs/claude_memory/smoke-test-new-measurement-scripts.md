---
name: smoke-test-new-measurement-scripts
description: Run every new measurement/experiment script on 2-3 items and check the output files before the full run
metadata:
  type: feedback
---

Before the first full run of a new board measurement script, run it in a tiny mode (2-3 questions or ~40 frames) and open the output files; check for ERROR rows, empty files, wrong units and that the two concurrent jobs really overlap.

**Why:** 2026-11-01/02 in the LLM project, three full runs were wasted or invalid: the PatchCore+VLM co-run used relative image paths from the wrong directory (every VLM row ERROR) and a per-thread frame count that made PatchCore outlive the VLM run; a night queue aborted on my own disk check and idled the board ~3 h; a vision-encoder test run during a speed sweep disturbed the sweep.
**How to apply:** add a SMOKE=1 switch to experiment scripts, check disk space and idle board before queuing, state the expected overlap/duration before launching, and never run other board work during a sweep. See [[llm-project-setup]] and [[chain-long-jobs-and-do-docs-while-waiting]].
