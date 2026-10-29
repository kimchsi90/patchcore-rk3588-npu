"""Build INT8 kNN heads for several categories, calibrated on real backbone embeddings.

Usage: python build_heads_int8.py <head_tag> <algo> <cat1> [cat2 ...]
head_tag example: random768_c0.01  ->  work/<cat>_256/knn_head_<tag>.onnx  and  knn_head_<tag>_int8.rknn
Calibration: embeddings of up to 100 training images (work/<cat>_256/calib) through the fp32 backbone.
"""
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort
from rknn.api import RKNN

TAG, ALGO = sys.argv[1:3]
CATS = sys.argv[3:]
BACKBONE = "@@ROOT_WSL@@/work/bottle_256/patchcore_npu_256.onnx"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def embed(sess, path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"cannot read image: {path}")
    x = ((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    return sess.run(None, {"image": x.astype(np.float32)})[0]


def main() -> int:
    sess = ort.InferenceSession(BACKBONE, providers=["CPUExecutionProvider"])
    for cat in CATS:
        work = f"@@ROOT_WSL@@/work/{cat}_256"
        onnx_path = f"{work}/knn_head_{TAG}.onnx"
        if not os.path.isfile(onnx_path):
            print(f"{cat}: head onnx not found: {onnx_path}", flush=True)
            continue
        cal_dir = f"{work}/head_calib"
        os.makedirs(cal_dir, exist_ok=True)
        paths = []
        for i, p in enumerate(sorted(os.listdir(f"{work}/calib"))[:100]):
            f = f"{cal_dir}/{i:03d}.npy"
            if not os.path.isfile(f):
                np.save(f, embed(sess, f"{work}/calib/{p}"))
            paths.append(f)
        lst = f"{work}/head_calib.txt"
        open(lst, "w").write("\n".join(paths) + "\n")
        rknn = RKNN(verbose=False)
        rknn.config(target_platform="rk3588", quantized_algorithm=ALGO)
        if rknn.load_onnx(model=onnx_path) != 0:
            print(f"{cat}: load_onnx failed", flush=True)
            continue
        if rknn.build(do_quantization=True, dataset=lst) != 0:
            print(f"{cat}: build failed", flush=True)
            continue
        out = f"{work}/knn_head_{TAG}_int8.rknn"
        if rknn.export_rknn(out) != 0:
            print(f"{cat}: export failed", flush=True)
            continue
        rknn.release()
        print(f"{cat}: exported {os.path.basename(out)} calib_images={len(paths)} size_MB={os.path.getsize(out) / 1e6:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
