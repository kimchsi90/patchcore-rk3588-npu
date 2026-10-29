"""TP rate, FP rate and F1 at the threshold that maximizes F1 on the test set (per category), baseline vs optimized.

Usage: python best_f1_tpfp.py   (reads work/<cat>_256/board_anomalib-default-fp16[-reconv1]_scores.csv and work/<cat>_224/board_final-mmse_scores.csv)
TP = share of defective images flagged, FP = share of normal images flagged. The threshold is chosen with the test labels, so the numbers
are an upper bound of what a threshold set without defect examples can reach.
"""
import csv
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"@@ROOT_WIN@@")
AD = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
LOCO = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
best = {r["category"]: r["best"] for r in csv.DictReader(open(ROOT / "results" / "autotune_best.csv"))}


def load(path):
    rows = list(csv.reader(open(path)))[1:]
    return np.array([int(r[1]) for r in rows]), np.array([float(r[2]) for r in rows])


def at_best_f1(y, s):
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    fn = y.sum() - tp
    f1 = 2 * tp / (2 * tp + fp + fn)
    k = int(np.argmax(f1))
    return tp[k] / y.sum(), fp[k] / (len(y) - y.sum()), float(f1[k])


def main() -> int:
    res = {"baseline": {}, "optimized": {}}
    for cat in AD + LOCO:
        bl = "board_anomalib-default-fp16-reconv1" if cat == "grid" else "board_anomalib-default-fp16"
        fl = "board_rmax-pf-mmse" if best[cat] == "pf" else "board_final-mmse"
        for cfg, path in (("baseline", ROOT / "work" / f"{cat}_256" / f"{bl}_scores.csv"), ("optimized", ROOT / "work" / f"{cat}_224" / f"{fl}_scores.csv")):
            if not path.is_file():
                print(f"missing {path}", file=sys.stderr)
                return 1
            res[cfg][cat] = at_best_f1(*load(path))
    with open(ROOT / "results" / "best_f1_tpfp.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["category", "config", "tp", "fp", "f1"])
        for cfg in res:
            for cat, v in res[cfg].items():
                wr.writerow([cat, cfg] + [f"{x:.4f}" for x in v])
    for name, cats in (("AD", AD), ("LOCO", LOCO), ("AD+LOCO", AD + LOCO)):
        for cfg in res:
            v = [res[cfg][c] for c in cats]
            print(f"{name:8s} {cfg:10s} TP {st.mean(x[0] for x in v):.3f}  FP {st.mean(x[1] for x in v):.3f}  F1 {st.mean(x[2] for x in v):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
