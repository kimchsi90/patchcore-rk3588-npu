"""Image-level metrics at the best threshold chosen on the test set itself (oracle, optimistic upper bound).

Usage: python threshold_metrics.py <label> <out.csv> <scores.csv> [<scores.csv> ...]
Each scores.csv has name,label,score (label 1 = defect). A score >= threshold is predicted as defect.
Reports the best-F1 threshold and the best-accuracy threshold per category and the mean of all categories.
"""
import csv
import os
import sys

import numpy as np

LABEL, OUT = sys.argv[1], sys.argv[2]
FILES = sys.argv[3:]


def best_thresholds(y: np.ndarray, s: np.ndarray):
    """Sweep every observed score as a threshold. Returns (f1, thr_f1, acc, thr_acc, tp, fp, fn, tn at best F1)."""
    best_f1 = (-1.0, 0.0, 0, 0, 0, 0)
    best_acc = (-1.0, 0.0)
    for t in np.unique(s):
        pred = s >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        acc = (tp + tn) / len(y)
        if f1 > best_f1[0]:
            best_f1 = (f1, float(t), tp, fp, fn, tn)
        if acc > best_acc[0]:
            best_acc = (acc, float(t))
    return best_f1, best_acc


def main() -> int:
    rows = []
    for path in FILES:
        if not os.path.isfile(path):
            print(f"missing scores file: {path}")
            return 1
        cat = os.path.basename(os.path.dirname(path)).rsplit("_", 1)[0]
        data = list(csv.reader(open(path)))[1:]
        y = np.array([int(r[1]) for r in data])
        s = np.array([float(r[2]) for r in data])
        if len(np.unique(y)) < 2:
            print(f"{cat}: only one class in {path}, labels shape={y.shape}")
            return 1
        f1, acc = best_thresholds(y, s)
        rows.append([cat, LABEL, f"{f1[0]:.4f}", f"{f1[1]:.4f}", f"{acc[0]:.4f}", f"{acc[1]:.4f}",
                     f1[2], f1[3], f1[4], f1[5]])
        print(f"{cat:11s} bestF1={f1[0]:.4f} (thr {f1[1]:.3f}) bestAcc={acc[0]:.4f} (thr {acc[1]:.3f}) "
              f"TP={f1[2]} FP={f1[3]} FN={f1[4]} TN={f1[5]}")
    new = not os.path.isfile(OUT)
    with open(OUT, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["category", "label", "best_f1", "thr_f1", "best_acc", "thr_acc", "tp", "fp", "fn", "tn"])
        wr.writerows(rows)
    print(f"mean bestF1={np.mean([float(r[2]) for r in rows]):.4f} bestAcc={np.mean([float(r[4]) for r in rows]):.4f} n={len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
