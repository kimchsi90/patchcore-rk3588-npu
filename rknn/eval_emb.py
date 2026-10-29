"""Score board-dumped embeddings with the category's original memory bank (kNN on the PC).

Usage: python eval_emb.py <emb.npy> <work_dir>
emb.npy: [N,C,H,W] float32 from board/dump_embeddings.py, one row per image in work_dir/test_labels.csv.
Scores: patch score = min L2 distance to memory_bank.npy, image score = max patch score,
anomaly map = nearest upsample to the input size + gaussian blur (sigma 4), same as rknn/sim_eval.py.
"""
import csv
import os
import sys

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

EMB, WORK = sys.argv[1], sys.argv[2]
CHUNK = 256  # patches per distance matrix, keeps the GPU/CPU matrix small for banks up to 32768 x 1536


def main() -> int:
    if not (os.path.isfile(EMB) and os.path.isdir(WORK)):
        print(f"missing input: emb={EMB} work={WORK}")
        return 1
    rows = list(csv.reader(open(os.path.join(WORK, "test_labels.csv"))))[1:]
    emb = np.load(EMB, mmap_mode="r")
    if emb.shape[0] != len(rows):
        print(f"row count mismatch: emb shape={emb.shape} dtype={emb.dtype} labels={len(rows)}")
        return 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = torch.from_numpy(np.load(os.path.join(WORK, "memory_bank.npy"))).float().to(dev)
    bank_sq = (bank * bank).sum(1)
    size = cv2.imread(os.path.join(WORK, "test", f"{rows[0][0]}.png")).shape[0]
    labels, scores, maps, masks = [], [], [], []
    for i, (name, label) in enumerate(rows):
        e = torch.from_numpy(np.ascontiguousarray(emb[i])).float().to(dev)
        c, h, w = e.shape
        if c != bank.shape[1]:
            print(f"channel mismatch: emb shape={tuple(e.shape)} dtype={e.dtype} device={dev} bank shape={tuple(bank.shape)}")
            return 1
        x = e.permute(1, 2, 0).reshape(-1, c)
        s = torch.empty(x.shape[0], device=dev)
        for a in range(0, x.shape[0], CHUNK):
            xs = x[a:a + CHUNK]
            d2 = (xs * xs).sum(1, keepdim=True) - 2.0 * xs @ bank.T + bank_sq[None, :]
            s[a:a + CHUNK] = d2.min(1).values.clamp_min(0).sqrt()
        s = s.reshape(h, w).cpu().numpy()
        maps.append(gaussian_filter(np.kron(s, np.ones((size // h,) * 2)), sigma=4).astype(np.float32))
        scores.append(float(s.max()))
        labels.append(int(label))
        mp = os.path.join(WORK, "test_masks", f"{name}.png")
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) if int(label) else np.zeros((size, size), np.uint8)
        if m is None:
            print(f"cannot read mask: {mp}")
            return 1
        masks.append(m > 127)
    with open(os.path.splitext(EMB)[0] + "_scores.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["name", "label", "score"])
        wr.writerows((r[0], lab, sc) for r, lab, sc in zip(rows, labels, scores))
    i_auc = roc_auc_score(labels, scores)
    p_auc = roc_auc_score(np.stack(masks).reshape(-1), np.stack(maps).reshape(-1))
    print(f"RESULT image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f} n={len(rows)} bank={tuple(bank.shape)} device={dev}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
