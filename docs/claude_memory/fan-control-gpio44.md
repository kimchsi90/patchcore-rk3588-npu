---
name: fan-control-gpio44
description: "Board fan = GPIO44 (gpiochip1 line 12) held by a gpioset process, 0 = on, 1 = off; pwm1 and sysfs export/unexport do not work (kernel 6.1)"
metadata:
  type: feedback
---

The ROCK 5A fan is switched through GPIO44 = gpiochip1 line 12 (0 = on, 1 = off). Use `board/fan.sh on|off`, which keeps the level with a `gpioset --mode=signal gpiochip1 12=<0|1>` process. The sysfs export is a trap: after it the pin ignores writes and stays low, and unexport leaves it low, so the fan keeps running (found 2026-10-29 when the user saw it running). Writing hwmon `pwm1` 0 or 255 changes nothing (the user said so on 2026-10-22: "pwm 값 바꿔도 팬 속도 같더라"; re-measured 2026-10-28 with identical all-core loads: cooldown after 80 s is 29-30 C with GPIO low, 36-37 C with GPIO high).

**Why:** I wrongly asserted on 2026-10-27 that the kernel-6 fan is the pwm-fan and rewrote fan.sh to use pwm1. Every speed run in the fan session of 2026-10-28 12:00 UTC ran effectively without a fan and hit 85 C. User: "0, 255는 효과 없었다고 했잖아."

**How to apply:** before any speed measurement check the fan with a short A/B cooldown (17 s load, then 80 s) instead of trusting `pwm1`/`cooling_state`; search the earlier conversation before asserting hardware facts. See [[speed-measurement-conditions]] and [[verify-cause-before-costly-actions]].

**Rule (user, 2026-10-29): turn the fan off only with `fan.sh off`** (it holds GPIO44 high with gpioset). Never use unexport, sysfs writes or pwm1 to turn it off: they leave the pin low and the fan keeps running, as happened after the 2026-10-28/29 sessions (the fan was still spinning when the user came to work). The PC can reboot or lose the session, so every board-side script must switch the fan off itself in its exit trap, and a fan that was left on must be reported.
