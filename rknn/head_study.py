"""Isolate the kNN head: fp32 backbone embeddings -> head in fp16 / INT8 (normal, mmse) in the RKNN simulator.

Calibration for the INT8 heads uses real embeddings (training images through the fp32 backbone), not random data.
Usage: python head_study.py <cat> <head.onnx> <setting> [<setting> ...]
setting = fp16 | int8-normal | int8-mmse | int8-kl   (calibration: 100 train embeddings)
Needs work/<cat>_256/{calib,test,test_masks,test_labels.csv} and the shared backbone ONNX.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from rknn.api import RKNN
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

CAT, HEAD_ONNX = sys.argv[1:3]
SETTINGS = sys.argv[3:]
WORK = f"@@ROOT_WSL@@/work/{CAT}_256"
BACKBONE = "@@ROOT_WSL@@/work/bottle_256/patchcore_npu_256.onnx"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def embed(sess, path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"cannot read image: {path}")
    im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = ((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    return sess.run(None, {"image": x.astype(np.float32)})[0]


def main() -> int:
    sess = ort.InferenceSession(BACKBONE, providers=["CPUExecutionProvider"])
    cal_dir = f"{WORK}/head_calib"
    os.makedirs(cal_dir, exist_ok=True)
    paths = []
    for i, p in enumerate(sorted(os.listdir(f"{WORK}/calib"))[:100]):
        f = f"{cal_dir}/{i:03d}.npy"
        if not os.path.isfile(f):
            np.save(f, embed(sess, f"{WORK}/calib/{p}"))
        paths.append(f)
    open(f"{WORK}/head_calib.txt", "w").write("\n".join(paths) + "\n")

    rows = list(csv.reader(open(f"{WORK}/test_labels.csv")))[1:]
    labels = np.array([int(l) for _, l in rows])
    t0 = time.perf_counter()
    test_emb = [embed(sess, f"{WORK}/test/{n}.png") for n, _ in rows]
    masks = []
    for n, l in rows:
        if int(l):
            masks.append(cv2.imread(f"{WORK}/test_masks/{n}.png", cv2.IMREAD_GRAYSCALE) > 127)
        else:
            masks.append(np.zeros((256, 256), bool))
    masks = np.stack(masks)
    print(f"embedded {len(rows)} test images in {time.perf_counter() - t0:.0f}s", flush=True)

    for setting in SETTINGS:
        t0 = time.perf_counter()
        quant = setting.startswith("int8")
        algo = {"int8-normal": "normal", "int8-mmse": "mmse", "int8-kl": "kl_divergence"}.get(setting, "normal")
        rknn = RKNN(verbose=False)
        rknn.config(target_platform="rk3588", quantized_algorithm=algo)
        if rknn.load_onnx(model=HEAD_ONNX) != 0:
            print(f"load_onnx failed: {HEAD_ONNX}")
            return 1
        if rknn.build(do_quantization=quant, dataset=f"{WORK}/head_calib.txt" if quant else None) != 0:
            print(f"build failed: setting={setting}")
            return 1
        if rknn.init_runtime() != 0:
            print("init_runtime (simulator) failed")
            return 1
        scores, maps = [], []
        for e in test_emb:
            out = rknn.inference(inputs=[e], data_format="nchw")
            m, xp = (out[0], out[1]) if out[0].size < out[1].size else (out[1], out[0])
            d2 = (xp[0].astype(np.float64) ** 2).sum(0).reshape(-1) - m.reshape(-1).astype(np.float64)
            s = np.sqrt(np.clip(d2, 0, None)).reshape(xp.shape[-2:])
            maps.append(gaussian_filter(np.kron(s, np.ones((256 // s.shape[0],) * 2)), sigma=4).astype(np.float32))
            scores.append(float(s.max()))
        i_auc = roc_auc_score(labels, scores)
        p_auc = roc_auc_score(masks.reshape(-1), np.stack(maps).reshape(-1))
        print(f"RESULT {CAT} head {setting}: image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f} "
              f"time_s={time.perf_counter() - t0:.0f}", flush=True)
        rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
