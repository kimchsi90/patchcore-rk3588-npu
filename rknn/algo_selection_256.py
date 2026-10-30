"""Split-half check of the quantization algorithm choice for the input 256 configuration (normal or mmse per category).

Usage: python algo_selection_256.py
Per category the test images are split at random into two halves (stratified, 200 splits). The algorithm with the higher image AUROC on half A is
chosen and its AUROC is measured on half B. Compared with always mmse and always normal. Reads work/<cat>_256/board_g256-d384-c0.01-{normal,mmse}_scores.csv.
Result 2026-10-30: choice 0.9548, always mmse 0.9559, always normal 0.9391 (20 categories): the choice does not beat always mmse.
"""
import csv
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CATS = "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper breakfast_box juice_bottle pushpins screw_bag splicing_connectors".split()


def load(p):
    rows = list(csv.reader(open(p)))[1:]
    return np.array([int(r[1]) for r in rows]), np.array([float(r[2]) for r in rows])


def main() -> int:
    rng = np.random.RandomState(0)
    res = {}
    for c in CATS:
        w = Path(r"E:\npu_test\work") / f"{c}_256"
        pn = w / ("board_g256-d384-c0.01-normal-k550_scores.csv" if c == "metal_nut" else "board_g256-d384-c0.01-normal_scores.csv")
        pm = w / "board_g256-d384-c0.01-mmse_scores.csv"
        y, sn = load(pn)
        y2, sm = load(pm)
        if not (y == y2).all():
            print(f"{c}: label order differs")
            return 1
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        g = {"choice": [], "mmse": [], "normal": [], "pick_normal": []}
        for _ in range(200):
            a, b = [], []
            for idx in (pos, neg):
                p = rng.permutation(idx)
                h = len(p) // 2
                a.extend(p[:h])
                b.extend(p[h:])
            a, b = np.array(a), np.array(b)
            if len(set(y[a])) < 2 or len(set(y[b])) < 2:
                continue
            pick_n = roc_auc_score(y[a], sn[a]) > roc_auc_score(y[a], sm[a])
            bn, bm = roc_auc_score(y[b], sn[b]), roc_auc_score(y[b], sm[b])
            g["choice"].append(bn if pick_n else bm)
            g["mmse"].append(bm)
            g["normal"].append(bn)
            g["pick_normal"].append(pick_n)
        res[c] = {k: float(np.mean(v)) for k, v in g.items()}
        print(f"{c:20s} choice {res[c]['choice']:.4f} mmse {res[c]['mmse']:.4f} normal {res[c]['normal']:.4f} picks normal {res[c]['pick_normal'] * 100:3.0f}%")
    print(f"mean {len(res)} categories: choice {st.mean(r['choice'] for r in res.values()):.4f}  always mmse {st.mean(r['mmse'] for r in res.values()):.4f}  "
          f"always normal {st.mean(r['normal'] for r in res.values()):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
