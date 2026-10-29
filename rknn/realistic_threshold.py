"""Image-level metrics with a threshold chosen WITHOUT looking at the test defects (a deployable estimate, unlike the oracle best-F1 threshold).

Usage: python realistic_threshold.py <label> <out.csv> <scores.csv> [<scores.csv> ...]
Each scores.csv has name,label,score (label 1 = defect). The normal test images are split in half at random: one half is the calibration
set (the stand-in for held-out normal images), the other half plus all defective images is the evaluation set. Training images cannot be
used for the calibration because the memory bank was built from them (their scores are too low).
Rules, threshold = a percentile of the calibration scores:  p100 (largest calibration score), p95.
Reported per category (mean over 200 random splits): true positive rate on defects, false positive rate on the held-out normals, F1.
"""
import csv
import os
import sys

import numpy as np

LABEL, OUT = sys.argv[1], sys.argv[2]
FILES = sys.argv[3:]
RULES = {"p100": 100.0, "p95": 95.0}
SPLITS = 200


def category_of(path: str) -> str:
    return os.path.basename(os.path.dirname(path)).rsplit("_", 1)[0]


def main() -> int:
    rows = []
    for path in FILES:
        data = list(csv.reader(open(path)))[1:]
        y = np.array([int(r[1]) for r in data])
        s = np.array([float(r[2]) for r in data])
        normal, defect = s[y == 0], s[y == 1]
        if len(normal) < 4 or len(defect) == 0:
            print(f"{path}: not enough images")
            return 1
        rng = np.random.RandomState(0)
        for rule, q in RULES.items():
            tpr, fpr, f1 = [], [], []
            for _ in range(SPLITS):
                idx = rng.permutation(len(normal))
                half = len(normal) // 2
                thr = np.percentile(normal[idx[:half]], q)
                held = normal[idx[half:]]
                tp = int((defect >= thr).sum())
                fp = int((held >= thr).sum())
                fn = len(defect) - tp
                tpr.append(tp / len(defect))
                fpr.append(fp / len(held))
                f1.append(2 * tp / (2 * tp + fp + fn))
            rows.append([category_of(path), LABEL, rule, f"{np.mean(tpr):.4f}", f"{np.mean(fpr):.4f}", f"{np.mean(f1):.4f}"])
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["category", "label", "rule", "tpr", "fpr", "f1"])
        wr.writerows(rows)
    for rule in RULES:
        sel = [r for r in rows if r[2] == rule]
        print(f"{LABEL} {rule}: mean TPR {np.mean([float(r[3]) for r in sel]):.4f}  FPR {np.mean([float(r[4]) for r in sel]):.4f}  "
              f"F1 {np.mean([float(r[5]) for r in sel]):.4f}  (n={len(sel)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
