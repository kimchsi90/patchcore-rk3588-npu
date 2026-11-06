---
name: ask-before-design-and-report-blocks
description: User wants questions before design/definition choices and an explicit report when an action is blocked
metadata:
  node_type: memory
  type: feedback
  originSessionId: b244024d-7ac7-4671-aa57-0742f96ed1e7
  modified: 2026-10-27T04:15:49.223Z
---

Ask the user before choosing something that defines the experiment (what the baseline is, which preprocessing, which model split, which datasets). Do not decide silently and continue. When an action is blocked by the auto-mode classifier or a permission rule, stop, tell the user which command was blocked and why, and ask them to unblock it or run it themselves. Do not carry on with a different route and do not leave the block out of the report.

**Why:** The runtime upgrade to 2.5.0 was blocked earlier, I kept measuring on the old 2.3.2 runtime and never said so clearly, so the user believed the runtime was already updated. The user said: "자동 승인 검사에 막혔으면 나한테 말해서 풀어달라고 하던가 직접 실행하라고 얘기했어야지" and "이런건 물어보던가".

Exception granted by the user on 2026-10-27: installing new packages and upgrading versions needed for the work (pip/uv on the PC, the board venv) does not need a question; report what was installed. System-wide changes (kernel, driver, system libraries) still need confirmation.

**How to apply:** Put every blocked or skipped step in the next report in plain words. For design choices with real cost (re-quantizing 18 models, changing the baseline) ask first with a recommendation. Routine measurements that were already agreed can run without asking.
