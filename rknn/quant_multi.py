"""Build ONE INT8 backbone (given algorithm + calibration list) and score it on several MVTec categories.

Scoring: backbone embeddings (simulator) + CPU fp32 kNN against each category's anomalib memory bank.
Usage: python quant_multi.py <algo> <calib.txt> <onnx> <cat1> [cat2 ...]
Per category it needs work/<cat>_256/{test,test_masks,test_labels.csv,memory_bank.npy}.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch
from rknn.api import RKNN
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

ALGO, CALIB, ONNX_PATH = sys.argv[1:4]
CATS = sys.argv[4:]
WORKROOT = "@@ROOT_WSL@@/work"


def load_test(work):
    rows = list(csv.reader(open(os.path.join(work, "test_labels.csv"))))[1:]
    imgs, labels, masks = [], [], []
    for name, label in rows:
        bgr = cv2.imread(os.path.join(work, "test", f"{name}.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"cannot read test image: {work}/{name}")
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        labels.append(int(label))
        if int(label):
            m = cv2.imread(os.path.join(work, "test_masks", f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise OSError(f"cannot read mask: {work}/{name}")
            masks.append(m > 127)
        else:
            masks.append(np.zeros(imgs[-1].shape[:2], bool))
    return np.stack(imgs), np.array(labels), np.stack(masks)


def score_map(emb, bank, bank_sq):
    _, c, h, w = emb.shape
    x = torch.from_numpy(np.ascontiguousarray(emb)).permute(0, 2, 3, 1).reshape(-1, c).float()
    d2 = (x * x).sum(1, keepdim=True) - 2.0 * x @ bank.T + bank_sq[None, :]
    return d2.min(1).values.clamp_min(0).sqrt().reshape(h, w).numpy()


def main() -> int:
    t0 = time.perf_counter()
    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[123.675, 116.28, 103.53]], std_values=[[58.395, 57.12, 57.375]],
                target_platform="rk3588", quantized_algorithm=ALGO)
    if rknn.load_onnx(model=ONNX_PATH) != 0:
        print(f"load_onnx failed: {ONNX_PATH}")
        return 1
    if rknn.build(do_quantization=True, dataset=CALIB) != 0:
        print(f"build failed: algo={ALGO} calib={CALIB}")
        return 1
    out = os.path.join(os.path.dirname(CALIB), f"backbone_int8_{ALGO}.rknn")
    if rknn.export_rknn(out) != 0:
        print(f"export_rknn failed: {out}")
        return 1
    if rknn.init_runtime() != 0:
        print("init_runtime (simulator) failed")
        return 1
    n_cal = len(open(CALIB).read().split())
    print(f"built {out} algo={ALGO} calib_images={n_cal} in {time.perf_counter() - t0:.0f}s", flush=True)
    for cat in CATS:
        work = f"{WORKROOT}/{cat}_256"
        imgs, labels, masks = load_test(work)
        bank = torch.from_numpy(np.load(f"{work}/memory_bank.npy")).float()
        bank_sq = (bank * bank).sum(1)
        scores, maps = [], []
        for im in imgs:
            s = score_map(rknn.inference(inputs=[im[None]], data_format="nhwc")[0], bank, bank_sq)
            maps.append(gaussian_filter(np.kron(s, np.ones((imgs.shape[1] // s.shape[0],) * 2)), sigma=4).astype(np.float32))
            scores.append(float(s.max()))
        i_auc = roc_auc_score(labels, scores)
        p_auc = roc_auc_score(masks.reshape(-1), np.stack(maps).reshape(-1))
        print(f"RESULT {cat} algo={ALGO} calib={n_cal} int8_sim: image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f}", flush=True)
    rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
