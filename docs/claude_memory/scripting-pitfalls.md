---
name: scripting-pitfalls
description: Recurring Windows/WSL/ssh scripting mistakes in this project and the checks that prevent them
metadata:
  node_type: memory
  type: feedback
  originSessionId: b244024d-7ac7-4671-aa57-0742f96ed1e7
  modified: 2026-10-27T03:58:56.991Z
---

Newline, quoting and ssh mistakes kept recurring. The full list with causes is in E:\npu_test\PITFALLS.md; run `pwsh tools\check_all.ps1` after editing scripts.

Short rules: edit strings that contain backslash escapes with the Edit tool, not with a Python heredoc replace (it turns `\n` into a real newline and breaks the file). Send board scripts as files, strip CR with `sed -i 's/\r$//'`, run them with `< /dev/null`. Never `pkill -f pattern` inside an ssh command (it kills its own shell), kill by PID. Do not put `< /dev/null` after `sudo -S` when the password comes through the pipe. Import torch before rknnlite 2.5.0. Parse result lines with a substring match, because runtime logs interleave with printed lines. Verify real output once before launching a long chain.

**Why:** The user asked on 2026-10-27 to record these problems and prevent them after the same newline/format errors cost several rounds of reruns.

**How to apply:** Check PITFALLS.md before writing a script that edits files, calls ssh or parses output. Add new pitfalls there.
