"""AUROC from board dumps of the full NPU graph (m and xproj per image).

Usage: python eval_full_dump.py <prefix> <work_dir>   (reads <prefix>_m.npy, <prefix>_x.npy)
"""
import csv
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

PREFIX, WORK = sys.argv[1], sys.argv[2]


def main() -> int:
    m = np.load(PREFIX + "_m.npy")
    x = np.load(PREFIX + "_x.npy")
    rows = list(csv.reader(open(os.path.join(WORK, "test_labels.csv"))))[1:]
    if m.shape[0] != len(rows) or x.shape[0] != len(rows):
        print(f"count mismatch: m={m.shape} x={x.shape} labels={len(rows)}")
        return 1
    size = x.shape[-1] * 8      # the NPU grid is input/8 (32 for 256, 28 for 224)
    scores, maps, masks, labels = [], [], [], []
    for i, (name, label) in enumerate(rows):
        h, w = x.shape[-2:]
        sq = x[i, 0].reshape(-1).astype(np.float64) if x.shape[1] == 1 else (x[i].astype(np.float64) ** 2).sum(0).reshape(-1)
        d2 = sq - m[i].astype(np.float64)
        s = np.sqrt(np.clip(d2, 0, None)).reshape(h, w)
        maps.append(gaussian_filter(np.kron(s, np.ones((size // h, size // w))), sigma=4).astype(np.float32))
        scores.append(float(s.max()))
        labels.append(int(label))
        if int(label):
            mk = cv2.imread(os.path.join(WORK, "test_masks", f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            if mk is None:
                print(f"cannot read mask: {name}")
                return 1
            masks.append(mk > 127)
        else:
            masks.append(np.zeros((size, size), bool))
    with open(PREFIX + "_scores.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["name", "label", "score"])
        wr.writerows((r[0], lab, sc) for r, lab, sc in zip(rows, labels, scores))
    i_auc = roc_auc_score(labels, scores)
    p_auc = roc_auc_score(np.stack(masks).reshape(-1), np.stack(maps).reshape(-1))
    print(f"RESULT board_full_graph: image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f} m={m.shape} x={x.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
