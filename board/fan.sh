#!/bin/bash
# Fan control through GPIO44 (active low: 0 = fan on, 1 = fan off). Needs root.
# Usage: sudo fan.sh on | off | status | release | auto [on_c] [off_c]
# The board's pwm-fan node (hwmon pwm1) did not change the fan speed, so only on/off is available.
# 'release' unexports the pin and hands it back to the kernel (the fan state then follows the default pin function).
set -eu

G=/sys/class/gpio
N=44

# Kernel 6.x (Radxa Debian): the fan is GPIO44 = gpiochip1 line 12 (active low: 0 = fan on, 1 = fan off). hwmon pwm1 has no effect (the user
# reported it on 2026-10-22; measured again on 2026-10-29). The sysfs export is not usable: after the export the pin ignores writes and stays low,
# and unexport leaves it low, so the fan keeps running. libgpiod holds the level while the gpioset process lives (measured: 80 s after an
# all-core load 29-30 C with 0, 36-37 C with 1). "release" stops the holder; the pin level then stays as it was.
if [ "$(uname -r | cut -d. -f1)" -ge 6 ]; then
  max_t() { local m=0 t z; for z in /sys/class/thermal/thermal_zone*/temp; do t=$(cat "$z"); [ "$t" -gt "$m" ] && m=$t; done; echo $((m / 1000)); }
  hold() { pkill -x gpioset 2>/dev/null; sleep 0.3; setsid gpioset --mode=signal gpiochip1 12="$1" > /dev/null 2>&1 < /dev/null & sleep 0.5; }
  fan_on() { hold 0; }
  fan_off() { hold 1; }
  case "${1:-}" in
    on)  fan_on ;;
    off) fan_off ;;
    release) pkill -x gpioset 2>/dev/null || true ;;
    status) echo "holder=$(pgrep -a gpioset | head -1 || true) temp=$(max_t)C (kernel $(uname -r))" ;;
    auto)
      ON_C=${2:-55}; OFF_C=${3:-45}; state=0; fan_off
      while true; do
        t=$(max_t)
        if [ "$state" = 0 ] && [ "$t" -ge "$ON_C" ]; then state=1; fan_on; fi
        if [ "$state" = 1 ] && [ "$t" -le "$OFF_C" ]; then state=0; fan_off; fi
        sleep 5
      done ;;
    *) echo "usage: $0 on|off|status|release|auto [on_c] [off_c]" >&2; exit 2 ;;
  esac
  exit 0
fi

export_pin() {
  [ -d "$G/gpio$N" ] || echo "$N" > "$G/export"
  echo out > "$G/gpio$N/direction"
}

max_temp_c() {
  local m=0 t z
  for z in /sys/class/thermal/thermal_zone*/temp; do
    t=$(cat "$z")
    [ "$t" -gt "$m" ] && m=$t
  done
  echo $((m / 1000))
}

case "${1:-}" in
  on)      export_pin; echo 0 > "$G/gpio$N/value" ;;
  off)     export_pin; echo 1 > "$G/gpio$N/value" ;;
  release) [ -d "$G/gpio$N" ] && echo "$N" > "$G/unexport" || true ;;
  status)
    if [ -d "$G/gpio$N" ]; then
      v=$(cat "$G/gpio$N/value")
      echo "gpio$N value=$v ($([ "$v" = 0 ] && echo fan-on || echo fan-off)) temp=$(max_temp_c)C"
    else
      echo "gpio$N not exported (pin owned by the kernel) temp=$(max_temp_c)C"
    fi ;;
  auto)
    ON_C=${2:-55}
    OFF_C=${3:-45}
    export_pin
    state=1
    echo 1 > "$G/gpio$N/value"
    while true; do
      t=$(max_temp_c)
      if [ "$state" = 1 ] && [ "$t" -ge "$ON_C" ]; then state=0; echo 0 > "$G/gpio$N/value"; fi
      if [ "$state" = 0 ] && [ "$t" -le "$OFF_C" ]; then state=1; echo 1 > "$G/gpio$N/value"; fi
      sleep 5
    done ;;
  *) echo "usage: $0 on|off|status|release|auto [on_c] [off_c]" >&2; exit 2 ;;
esac
