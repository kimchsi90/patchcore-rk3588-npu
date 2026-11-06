---
name: free-run-window-until-monday
description: User allowed unrestricted board and PC runs (fan included) from Fri 2026-10-30 until Mon 2026-11-02 08:00 KST
metadata:
  type: project
---

From 2026-10-30 (Fri) until Monday 2026-11-02 08:00 KST the user said "마음대로 돌려도 돼": fan-on speed sessions and long board/PC jobs may run at any time of day, not only 21:00-08:00 KST (board clock is UTC, 08:00 KST Mon = 23:00 UTC Sun).

**Why:** the weekly fan window rule (see [[fan-control-gpio44]]) was about noise; the user lifted it for the weekend so the remaining checks can finish.

**How to apply:** after Mon 08:00 KST go back to the 21:00-08:00 KST fan rule. Still keep the safeguards (cool to <=55 C per run, 85 C abort, log npu_min, drop npu<1000 MHz runs). Destructive actions (deleting files) still need the user's go-ahead unless they said otherwise for that item. See [[target-fps-120]].
