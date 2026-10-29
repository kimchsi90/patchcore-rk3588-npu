#!/bin/bash
# Pin NPU and DDR (dmc) governors for stable benchmarks. Needs root.
# Usage: sudo npu_perf.sh perf     # fixed max frequency
#        sudo npu_perf.sh restore  # back to the defaults seen on this board
set -eu

NPU=/sys/class/devfreq/fdab0000.npu
DMC=/sys/class/devfreq/dmc

case "${1:-}" in
  perf)    NPU_GOV=performance;     DMC_GOV=performance ;;
  restore) NPU_GOV=rknpu_ondemand;  DMC_GOV=dmc_ondemand ;;
  *) echo "usage: $0 perf|restore" >&2; exit 2 ;;
esac

for d in "$NPU" "$DMC"; do
  if [ ! -w "$d/governor" ]; then
    echo "not writable (run as root?): $d/governor" >&2
    exit 1
  fi
done

echo "$NPU_GOV" > "$NPU/governor"
echo "$DMC_GOV" > "$DMC/governor"
echo "npu: $(cat $NPU/governor) $(cat $NPU/cur_freq)"
echo "dmc: $(cat $DMC/governor) $(cat $DMC/cur_freq)"
