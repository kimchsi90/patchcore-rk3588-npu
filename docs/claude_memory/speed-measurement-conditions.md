---
name: speed-measurement-conditions
description: How FPS must be measured - fan on only inside the allowed window, CPU governor performance during measurement for the optimized config, baseline keeps the default governor
metadata:
  type: feedback
---

FPS of the optimized configuration is measured with the CPU governor set to `performance` and the fan on (reduces scatter, makes runs comparable). The baseline keeps the default governor policy (ondemand). NPU and DDR are pinned to performance for both. The fan may run only between 21:00 and 08:00 (user's allowance, 2026-10-28); outside that window the fan stays off and no speed is measured, because thermal limiting makes the numbers meaningless (the board reaches 85 C in about 4.5 minutes without the fan and the NPU drops from 1000 to 800 MHz).

**Why:** the user wants comparable, low-variance numbers and a baseline that reflects the library/OS defaults. The user also clarified that "performance only" is something allowed in that time window, not a request to fix the system permanently, so the governor is changed only while measuring and restored afterwards.

**How to apply:** use `board/fan_session.sh` (waits for the window, holds the fan at 255, stops at 85 C or at the end of the window, restores governors). Log NPU frequency and temperature with every speed value and drop runs below 1000 MHz. Do not try low fan duty to be quiet: the kernel rewrites pwm1. Related: [[baseline-is-defaults]], [[measure-and-apply-rules]].
