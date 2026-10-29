"""AUROC of the full NPU graph (backbone + PCA + kNN on the NPU) in fp32 (ORT), fp16 and INT8 (RKNN simulator).

Usage: python sim_eval_full.py <work_dir> <full.onnx> [mode ...]
The CPU only adds ||x||^2: patch d^2 = ||xproj||^2 - m.
"""
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort
from rknn.api import RKNN
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

WORK, ONNX_PATH = sys.argv[1], sys.argv[2]
MODES = sys.argv[3:] or ["fp32", "fp16", "int8"]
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
        if int(label):
            m = cv2.imread(os.path.join(WORK, "test_masks", f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise OSError(f"cannot read mask: {name}")
            masks.append(m > 127)
        else:
            masks.append(np.zeros(imgs[-1].shape[:2], bool))
    return np.stack(imgs), np.array(labels), np.stack(masks)


def patch_scores(m: np.ndarray, xproj: np.ndarray) -> np.ndarray:
    h, w = xproj.shape[-2:]
    x2 = (xproj.reshape(xproj.shape[1], -1).astype(np.float64) ** 2).sum(0)      # [h*w]
    d2 = x2 - m.reshape(-1).astype(np.float64)
    return np.sqrt(np.clip(d2, 0, None)).reshape(h, w)


def evaluate(name, fn, imgs, labels, masks):
    size = imgs.shape[1]
    scores, maps = [], []
    for im in imgs:
        s = patch_scores(*fn(im))
        maps.append(gaussian_filter(np.kron(s, np.ones((size // s.shape[0],) * 2)), sigma=4).astype(np.float32))
        scores.append(float(s.max()))
    i_auc = roc_auc_score(labels, scores)
    p_auc = roc_auc_score(masks.reshape(-1), np.stack(maps).reshape(-1))
    print(f"RESULT {name}: image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f}")
    return np.array(scores)


def build(quant: bool) -> RKNN:
    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[123.675, 116.28, 103.53]], std_values=[[58.395, 57.12, 57.375]],
                target_platform="rk3588")
    if rknn.load_onnx(model=ONNX_PATH) != 0:
        raise RuntimeError(f"load_onnx failed: {ONNX_PATH}")
    if rknn.build(do_quantization=quant, dataset=os.path.join(WORK, "calib.txt") if quant else None) != 0:
        raise RuntimeError(f"build failed: quant={quant}")
    if rknn.init_runtime() != 0:
        raise RuntimeError("init_runtime (simulator) failed")
    return rknn


def main() -> int:
    imgs, labels, masks = load_test()
    ref = None
    if "fp32" in MODES:
        sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]

        def run_ort(im):
            x = ((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
            out = dict(zip(names, sess.run(None, {"image": x.astype(np.float32)})))
            return out["m"], out["xproj"]
        ref = evaluate("fp32_onnx", run_ort, imgs, labels, masks)
    for mode in [m for m in MODES if m != "fp32"]:
        rknn = build(quant=(mode == "int8"))

        def run_rknn(im, rknn=rknn):
            o = rknn.inference(inputs=[im[None]], data_format="nhwc")
            return o[0], o[1]
        s = evaluate(f"{mode}_sim", run_rknn, imgs, labels, masks)
        if ref is not None:
            print(f"RESULT {mode} vs fp32 image-score rel diff mean={np.mean(np.abs(s - ref) / ref):.4f}")
        rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
