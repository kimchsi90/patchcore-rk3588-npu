"""AUROC (anomalib's own metric class, sklearn as a cross-check) of the full anomalib RKNN model outputs (pred_score, anomaly_map) dumped by board/dump_anomalib.py.

Usage: python eval_anomalib.py <work_dir> <prefix>   (reads <prefix>_score.npy and <prefix>_map.npy)
Also writes <prefix>_scores.csv (name,label,score) for threshold_metrics.py.
"""
import csv
import os
import sys

import cv2
import numpy as np
import torch
from anomalib.metrics.auroc import _AUROC   # the class behind anomalib's image_AUROC / pixel_AUROC
from sklearn.metrics import roc_auc_score

WORK, PREFIX = sys.argv[1], sys.argv[2]


def main() -> int:
    rows = list(csv.reader(open(os.path.join(WORK, "test_labels.csv"))))[1:]
    sc = np.load(PREFIX + "_score.npy")
    mp = np.load(PREFIX + "_map.npy").astype(np.float32)
    if sc.shape[0] != len(rows) or mp.shape[0] != len(rows):
        print(f"count mismatch: score={sc.shape} map={mp.shape} labels={len(rows)}")
        return 1
    labels = np.array([int(r[1]) for r in rows])
    masks = []
    for n, l in rows:
        if int(l):
            m = cv2.imread(os.path.join(WORK, "test_masks", f"{n}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                print(f"cannot read mask: {n}")
                return 1
            masks.append(m > 127)
        else:
            masks.append(np.zeros(mp.shape[1:], bool))
    with open(PREFIX + "_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "label", "score"])
        w.writerows((r[0], int(r[1]), float(s)) for r, s in zip(rows, sc))
    gt = np.stack(masks).reshape(-1)
    img_metric, pix_metric = _AUROC(), _AUROC()
    # anomalib normalizes scores to [0, 1] before the metric (torchmetrics applies a sigmoid to values outside [0, 1]);
    # min-max scaling keeps the ranking, so the AUROC is the same as on the raw scores
    sc_n = (sc - sc.min()) / (sc.max() - sc.min())
    mp_n = (mp - mp.min()) / (mp.max() - mp.min())
    img_metric.update(torch.from_numpy(sc_n.astype(np.float32)), torch.from_numpy(labels))
    pix_metric.update(torch.from_numpy(mp_n.reshape(-1).astype(np.float32)), torch.from_numpy(gt.astype(np.int64)))
    i_auc, p_auc = float(img_metric.compute()), float(pix_metric.compute())
    i_sk, p_sk = roc_auc_score(labels, sc), roc_auc_score(gt, mp.reshape(-1))   # cross-check with sklearn
    print(f"RESULT image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f} n={len(rows)} map={mp.shape} sklearn={i_sk:.4f}/{p_sk:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
