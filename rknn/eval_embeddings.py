"""Compute image/pixel AUROC on the PC from embeddings dumped on the board.

Usage: python eval_embeddings.py <embeddings.npy> <work_dir> <memory_bank.npy>
"""
import csv
import os
import sys

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

EMB_PATH, WORK, BANK_PATH = sys.argv[1:4]


def main() -> int:
    emb = np.load(EMB_PATH, mmap_mode="r")
    rows = list(csv.reader(open(os.path.join(WORK, "test_labels.csv"))))[1:]
    if emb.shape[0] != len(rows):
        print(f"count mismatch: embeddings={emb.shape} labels={len(rows)}")
        return 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = torch.from_numpy(np.load(BANK_PATH)).float().to(dev)
    bank_sq = (bank * bank).sum(1)

    labels, img_scores, maps, masks = [], [], [], []
    for i, (name, label) in enumerate(rows):
        e = torch.from_numpy(np.array(emb[i])).float().to(dev)  # [C,H,W]
        c, h, w = e.shape
        x = e.permute(1, 2, 0).reshape(-1, c)
        d2 = (x * x).sum(1, keepdim=True) - 2.0 * x @ bank.T + bank_sq[None, :]
        s = d2.min(1).values.clamp_min(0).sqrt().reshape(h, w).cpu().numpy()
        size = 256
        maps.append(gaussian_filter(np.kron(s, np.ones((size // h, size // w))), sigma=4).astype(np.float32))
        img_scores.append(float(s.max()))
        labels.append(int(label))
        mp = os.path.join(WORK, "test_masks", f"{name}.png")
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) if int(label) else np.zeros((size, size), np.uint8)
        if m is None:
            print(f"cannot read mask: {mp}")
            return 1
        masks.append(m > 127)

    i_auc = roc_auc_score(labels, img_scores)
    p_auc = roc_auc_score(np.stack(masks).reshape(-1), np.stack(maps).reshape(-1))
    print(f"RESULT board_npu: image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f} emb={emb.shape} {emb.dtype}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
