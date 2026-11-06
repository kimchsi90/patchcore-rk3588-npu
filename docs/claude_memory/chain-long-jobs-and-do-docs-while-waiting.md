---
name: chain-long-jobs-and-do-docs-while-waiting
description: Overnight run stalled 6 h because no watcher woke me after a long build; chain next steps and write docs while waiting
metadata:
  type: feedback
---

On 2026-10-30 the user ("아침까지 멈추지 말고") expected a full wrap-up; I ended the turn while the mmse builds ran and nothing was set to wake me, so ~6 h passed and docs were written late.

**Why:** a turn ends when I stop calling tools; only background-task completion notices wake me. The build-finished event had no watcher and the post-build board eval was not chained. I also postponed docs that did not depend on the pending result.

**How to apply:** for every long job (a) chain the next step in the same background script (build -> upload -> eval -> session), (b) arm one watcher with run_in_background for the final event, (c) use the waiting time for anything not blocked (report, README, analysis scripts, offline metrics). Never end the turn with "waiting" and no armed watcher. See [[ask-before-design-and-report-blocks]].
