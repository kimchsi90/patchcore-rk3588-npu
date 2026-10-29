"""Image-level and pixel-level metrics of the host-side variants on the INT8 board dumps, for the 1% and the 2% coreset models.

Usage: python eval_variants_threshold.py
Configs: coreset 1% (final models) and 2%  x  image score = max / mean of the top 3 / 5 / 10 patch distances  x  map sigma 4 / 6 / 8.
Per category: image AUROC, oracle best F1 (threshold chosen on the test set), realistic threshold (half of the normal test images as calibration,
200 random splits, rules p100 / p95 as in realistic_threshold.py), pixel AUROC. Writes results/variants_threshold.csv and prints the group means.
"""
import csv
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

ROOT = Path(r"@@ROOT_WIN@@")
AD = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
LOCO = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
TOPK, SIGMAS, SPLITS = (1, 3, 5, 10), (4, 6, 8), 200
best = {r["category"]: r["best"] for r in csv.DictReader(open(ROOT / "results" / "autotune_best.csv"))}


def best_f1(y, s):
    order = np.argsort(-s)
    ys = y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    return float((2 * tp / (2 * tp + fp + (y.sum() - tp))).max())


def realistic(normal, defect, q):
    rng = np.random.RandomState(0)
    tpr, fpr, f1 = [], [], []
    for _ in range(SPLITS):
        idx = rng.permutation(len(normal))
        half = len(normal) // 2
        thr = np.percentile(normal[idx[:half]], q)
        held = normal[idx[half:]]
        tp, fp = int((defect >= thr).sum()), int((held >= thr).sum())
        tpr.append(tp / len(defect)); fpr.append(fp / len(held)); f1.append(2 * tp / (2 * tp + fp + len(defect) - tp))
    return np.mean(tpr), np.mean(fpr), np.mean(f1)


def main() -> int:
    out = []
    for cat in AD + LOCO:
        work = ROOT / "work" / f"{cat}_224"
        rows = list(csv.reader(open(work / "test_labels.csv")))[1:]
        y = np.array([int(r[1]) for r in rows])
        masks = None
        for cfg, pre in (("1pct", "board_rmax-pf-mmse" if best[cat] == "pf" else "board_final-mmse"), ("2pct", "board_ratio2-mmse")):
            m, x = np.load(work / f"{pre}_m.npy"), np.load(work / f"{pre}_x.npy")
            h, w = x.shape[-2:]
            size = h * 8
            s_all = np.stack([np.sqrt(np.clip((x[i].astype(np.float64) ** 2).sum(0).reshape(-1) - m[i].astype(np.float64), 0, None)).reshape(h, w) for i in range(len(rows))])
            flat = np.sort(s_all.reshape(len(rows), -1), axis=1)[:, ::-1]
            if masks is None:
                masks = np.stack([cv2.imread(str(work / "test_masks" / f"{r[0]}.png"), cv2.IMREAD_GRAYSCALE) > 127 if int(r[1]) else np.zeros((size, size), bool) for r in rows]).reshape(-1)
            up = np.stack([np.kron(s, np.ones((size // h, size // w))) for s in s_all]).astype(np.float32)
            pix = {sg: roc_auc_score(masks, np.stack([gaussian_filter(u, sigma=sg) for u in up]).astype(np.float32).reshape(-1)) for sg in SIGMAS}
            for k in TOPK:
                sc = flat[:, :k].mean(1)
                n, d = sc[y == 0], sc[y == 1]
                r100, r95 = realistic(n, d, 100.0), realistic(n, d, 95.0)
                out.append([cat, "AD" if cat in AD else "LOCO", cfg, k, f"{roc_auc_score(y, sc):.4f}", f"{best_f1(y, sc):.4f}",
                            f"{r100[0]:.4f}", f"{r100[1]:.4f}", f"{r100[2]:.4f}", f"{r95[0]:.4f}", f"{r95[1]:.4f}", f"{r95[2]:.4f}"] + [f"{pix[sg]:.4f}" for sg in SIGMAS])
        print(cat, flush=True)
    cols = ["category", "group", "config", "topk", "image_auroc", "best_f1", "p100_tpr", "p100_fpr", "p100_f1", "p95_tpr", "p95_fpr", "p95_f1"] + [f"pixel_s{s}" for s in SIGMAS]
    with open(ROOT / "results" / "variants_threshold.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(cols); wr.writerows(out)
    print("group config topk | image_auroc best_f1 | p100 tpr/fpr/f1 | p95 tpr/fpr/f1 | pixel s4/s6/s8")
    for g in ("AD", "LOCO"):
        for cfg in ("1pct", "2pct"):
            for k in TOPK:
                sel = [r for r in out if r[1] == g and r[2] == cfg and r[3] == k]
                mu = lambda i: st.mean(float(r[i]) for r in sel)
                print(f"{g} {cfg} top{k:<2d} | {mu(4):.4f} {mu(5):.4f} | {mu(6):.3f}/{mu(7):.3f}/{mu(8):.3f} | {mu(9):.3f}/{mu(10):.3f}/{mu(11):.3f} | {mu(12):.4f}/{mu(13):.4f}/{mu(14):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
