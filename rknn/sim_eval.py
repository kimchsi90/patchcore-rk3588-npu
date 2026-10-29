"""Compare fp32 (ONNX), fp16 and INT8 (RKNN simulator on x86) AUROC on one MVTec category.

Usage: python sim_eval.py <work_dir> <onnx> <memory_bank.npy> [mode ...]
work_dir has calib.txt, test/, test_labels.csv, test_masks/ (made by export/prep_data.py).
modes: fp32 fp16 int8 (default: all three)
Scores: patch score = min L2 distance to the memory bank, image score = max patch score,
anomaly map = nearest upsample to input size + gaussian blur (sigma 4).
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch
from rknn.api import RKNN
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

WORK, ONNX_PATH, BANK_PATH = sys.argv[1], sys.argv[2], sys.argv[3]
MODES = sys.argv[4:] or ["fp32", "fp16", "int8"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_test():
    rows = list(csv.reader(open(os.path.join(WORK, "test_labels.csv"))))[1:]
    imgs, labels, masks = [], [], []
    for name, label in rows:
        bgr = cv2.imread(os.path.join(WORK, "test", f"{name}.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"cannot read test image: {name}")
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        labels.append(int(label))
        mp = os.path.join(WORK, "test_masks", f"{name}.png")
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) if int(label) else np.zeros(imgs[-1].shape[:2], np.uint8)
        if m is None:
            raise OSError(f"cannot read mask: {mp}")
        masks.append(m > 127)
    return np.stack(imgs), np.array(labels), np.stack(masks)


def knn_scores(emb: np.ndarray, bank: torch.Tensor, bank_sq: torch.Tensor) -> np.ndarray:
    """emb [1,C,H,W] -> patch score map [H,W]."""
    _, c, h, w = emb.shape
    x = torch.from_numpy(np.ascontiguousarray(emb)).permute(0, 2, 3, 1).reshape(-1, c).float()
    d2 = (x * x).sum(1, keepdim=True) - 2.0 * x @ bank.T + bank_sq[None, :]
    return d2.min(1).values.clamp_min(0).sqrt().reshape(h, w).numpy()


def embed_fp32(sess, img):
    x = ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    return sess.run(None, {"image": x.astype(np.float32)})[0]


def evaluate(name, embed_fn, imgs, labels, masks, bank, bank_sq):
    size = imgs.shape[1]
    img_scores, maps = [], []
    t0 = time.perf_counter()
    for img in imgs:
        emb = embed_fn(img)
        s = knn_scores(emb, bank, bank_sq)
        amap = gaussian_filter(np.kron(s, np.ones((size // s.shape[0],) * 2)), sigma=4)
        maps.append(amap.astype(np.float32))
        img_scores.append(float(s.max()))
    maps = np.stack(maps)
    i_auc = roc_auc_score(labels, img_scores)
    p_auc = roc_auc_score(masks.reshape(-1), maps.reshape(-1))
    print(f"RESULT {name}: image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f} "
          f"emb={emb.shape} {emb.dtype} time_s={time.perf_counter() - t0:.0f}")
    return np.array(img_scores)


def build_rknn(quant: bool):
    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[123.675, 116.28, 103.53]], std_values=[[58.395, 57.12, 57.375]],
                target_platform="rk3588")
    if rknn.load_onnx(model=ONNX_PATH) != 0:
        raise RuntimeError(f"load_onnx failed: {ONNX_PATH}")
    if rknn.build(do_quantization=quant, dataset=os.path.join(WORK, "calib.txt") if quant else None) != 0:
        raise RuntimeError(f"build failed: quant={quant}")
    if rknn.init_runtime() != 0:  # no target -> x86 simulator
        raise RuntimeError("init_runtime (simulator) failed")
    return rknn


def main() -> int:
    imgs, labels, masks = load_test()
    bank = torch.from_numpy(np.load(BANK_PATH)).float()
    bank_sq = (bank * bank).sum(1)
    print(f"test={len(imgs)} defects={int(labels.sum())} img={imgs.shape} bank={tuple(bank.shape)}")

    scores = {}
    if "fp32" in MODES:
        sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
        scores["fp32"] = evaluate("fp32_onnx", lambda im: embed_fp32(sess, im), imgs, labels, masks, bank, bank_sq)
    for mode in [m for m in MODES if m != "fp32"]:
        rknn = build_rknn(quant=(mode == "int8"))
        scores[mode] = evaluate(f"{mode}_sim", lambda im: rknn.inference(inputs=[im[None]], data_format="nhwc")[0],
                                imgs, labels, masks, bank, bank_sq)
        rknn.release()
    if "fp32" in scores:
        for m, s in scores.items():
            if m != "fp32":
                print(f"RESULT {m} vs fp32 image-score rel diff mean={np.mean(np.abs(s - scores['fp32']) / scores['fp32']):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
