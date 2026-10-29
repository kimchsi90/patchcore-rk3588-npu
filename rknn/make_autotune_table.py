"""Choose the fastest kNN head variant per category from results/autotune.csv and write results/autotune_best.csv.

Usage: python make_autotune_table.py [min_gain_percent]
A hybrid variant replaces the rmax_pf baseline only when its mean FPS over the rounds beats the baseline by more than min_gain_percent
(default 1.0), so measurement noise does not switch the graph. Among the variants that qualify the fastest one is taken.
"""
import csv
import os
import statistics as st
import sys
from collections import defaultdict

MIN_GAIN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SRC = os.path.join(os.path.dirname(__file__), "..", "results", "autotune.csv")
DST = os.path.join(os.path.dirname(__file__), "..", "results", "autotune_best.csv")


def main() -> int:
    if not os.path.exists(SRC):
        print(f"missing: {SRC}")
        return 1
    fps = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(SRC)):
        fps[r["category"]][r["variant"]].append(float(r["fps"]))
    rows = []
    for cat, per in fps.items():
        mean = {v: st.mean(x) for v, x in per.items()}
        base = mean.get("pf")
        if base is None:
            print(f"{cat}: no pf baseline measurement")
            continue
        best, gain = "pf", 0.0
        for v, f in mean.items():
            g = (f / base - 1) * 100
            if v != "pf" and g > MIN_GAIN and f > mean[best]:
                best, gain = v, g
        rows.append([cat, best, f"{mean[best]:.1f}", f"{base:.1f}", f"{(mean[best] / base - 1) * 100:+.1f}"] +
                    [f"{v}={mean[v]:.1f}" for v in sorted(mean)])
    with open(DST, "w", newline="") as f:
        csv.writer(f).writerows([["category", "best", "best_fps", "pf_fps", "gain_pct", "all_variants"]] + sorted(rows))
    for r in sorted(rows):
        print(f"{r[0]:20s} best={r[1]:7s} {r[2]:>6s} FPS (pf {r[3]}, {r[4]}%)   " + " ".join(r[5:]))
    g = [float(r[4]) for r in rows]
    print(f"mean gain over {len(rows)} categories: {st.mean(g):+.1f}%  (min {min(g):+.1f}%, max {max(g):+.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
