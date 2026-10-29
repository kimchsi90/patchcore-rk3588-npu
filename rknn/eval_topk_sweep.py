"""Image AUROC and realistic-threshold F1 of the image score = mean of the top-k patch distances, k from 1 to 784, per category.

Usage: python eval_topk_sweep.py   (INT8 board dumps of the final 1% models; writes results/topk_sweep.csv)
Small defects need a small k (a mean over many normal patches hides them), large defects profit from a large k.
"""
import csv
import statistics as st
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(r"@@ROOT_WIN@@")
AD = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
LOCO = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
KS = (1, 3, 5, 10, 20, 30, 50, 100, 200, 400, 784)
best = {r["category"]: r["best"] for r in csv.DictReader(open(ROOT / "results" / "autotune_best.csv"))}


def f1_p(normal, defect, q, splits=200):
    rng = np.random.RandomState(0)
    out = []
    for _ in range(splits):
        idx = rng.permutation(len(normal)); half = len(normal) // 2
        thr = np.percentile(normal[idx[:half]], q)
        tp, fp = int((defect >= thr).sum()), int((normal[idx[half:]] >= thr).sum())
        out.append(2 * tp / (2 * tp + fp + len(defect) - tp))
    return float(np.mean(out))


def main() -> int:
    rows = []
    for cat in AD + LOCO:
        work = ROOT / "work" / f"{cat}_224"
        pre = "board_rmax-pf-mmse" if best[cat] == "pf" else "board_final-mmse"
        m, x = np.load(work / f"{pre}_m.npy"), np.load(work / f"{pre}_x.npy")
        y = np.array([int(r[1]) for r in list(csv.reader(open(work / "test_labels.csv")))[1:]])
        s = np.sqrt(np.clip((x.astype(np.float64) ** 2).sum(1).reshape(len(y), -1) - m.astype(np.float64), 0, None))
        flat = np.sort(s, axis=1)[:, ::-1]
        for k in KS:
            sc = flat[:, :k].mean(1)
            rows.append([cat, "AD" if cat in AD else "LOCO", k, f"{roc_auc_score(y, sc):.4f}", f"{f1_p(sc[y == 0], sc[y == 1], 100.0):.4f}", f"{f1_p(sc[y == 0], sc[y == 1], 95.0):.4f}"])
    with open(ROOT / "results" / "topk_sweep.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["category", "group", "k", "image_auroc", "p100_f1", "p95_f1"]); wr.writerows(rows)
    print("group k | image_auroc | p100_f1 | p95_f1  (means)")
    for g in ("AD", "LOCO"):
        for k in KS:
            sel = [r for r in rows if r[1] == g and r[2] == k]
            print(g, f"k={k:<4d}", *(f"{st.mean(float(r[i]) for r in sel):.4f}" for i in (3, 4, 5)))
    print("\nper category image AUROC (k=1 | 3 5 10 20 30 50 100 200 400 784), * = best k")
    for cat in AD + LOCO:
        v = [(r[2], float(r[3])) for r in rows if r[0] == cat]
        b = max(v, key=lambda t: t[1])[0]
        print(f"{cat:20s}", " ".join(f"{a:.4f}{'*' if k == b else ' '}" for k, a in v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
