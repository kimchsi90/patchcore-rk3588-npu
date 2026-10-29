"""Cross-validated choice of the quantization algorithm (normal or mmse) with a small labeled validation set.

Usage: python algo_selection_cv.py
Per category the test images are split at random into two halves (stratified, 200 splits). The algorithm with the higher image AUROC on half A is
chosen (ties: mmse); the AUROC of the choice is measured on half B. Compared with always mmse and always normal.
Reads work/<cat>_224/board_rmax-pf-normal_scores.csv and board_rmax-pf-mmse_scores.csv (name,label,score).
"""
import csv
import statistics as st
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(r"@@ROOT_WIN@@")
CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
        "wood", "zipper", "breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]


def load(p):
    rows = list(csv.reader(open(p)))[1:]
    return np.array([int(r[1]) for r in rows]), np.array([float(r[2]) for r in rows])


def main() -> int:
    rng = np.random.RandomState(0)
    res = {}
    for cat in CATS:
        w = ROOT / "work" / f"{cat}_224"
        pn, pm = w / "board_rmax-pf-normal_scores.csv", w / "board_rmax-pf-mmse_scores.csv"
        if not (pn.is_file() and pm.is_file()):
            continue
        y, sn = load(pn); y2, sm = load(pm)
        if not (y == y2).all():
            print(f"{cat}: label order differs"); return 1
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        got = {"choice": [], "mmse": [], "normal": [], "pick_normal": []}
        for _ in range(200):
            a, b = [], []
            for idx in (pos, neg):
                p = rng.permutation(idx); h = len(p) // 2
                a.extend(p[:h]); b.extend(p[h:])
            a, b = np.array(a), np.array(b)
            if len(set(y[a])) < 2 or len(set(y[b])) < 2:
                continue
            an, am = roc_auc_score(y[a], sn[a]), roc_auc_score(y[a], sm[a])
            pick_n = an > am
            bn, bm = roc_auc_score(y[b], sn[b]), roc_auc_score(y[b], sm[b])
            got["choice"].append(bn if pick_n else bm); got["mmse"].append(bm); got["normal"].append(bn); got["pick_normal"].append(pick_n)
        res[cat] = {k: float(np.mean(v)) for k, v in got.items()}
        print(f"{cat:20s} choice {res[cat]['choice']:.4f}  mmse {res[cat]['mmse']:.4f}  normal {res[cat]['normal']:.4f}  picks normal {res[cat]['pick_normal']*100:3.0f}%")
    cs = list(res)
    print(f"\nmean over {len(cs)} categories: choice {st.mean(res[c]['choice'] for c in cs):.4f}  always mmse {st.mean(res[c]['mmse'] for c in cs):.4f}  always normal {st.mean(res[c]['normal'] for c in cs):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
