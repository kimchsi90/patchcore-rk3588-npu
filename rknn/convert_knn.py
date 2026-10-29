"""Convert a kNN ONNX (float input, no image preprocessing) to RKNN for rk3588.

Usage: python convert_knn.py <onnx> <out.rknn> <int8|fp16> [n_calib]
INT8 uses random normal .npy calibration inputs (speed tests only).
"""
import os
import sys

import numpy as np
import onnx
from rknn.api import RKNN

ONNX_PATH, OUT_PATH, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
N_CALIB = int(sys.argv[4]) if len(sys.argv) > 4 else 20


def input_shape(path: str):
    m = onnx.load(path)
    return [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]


def make_calib(shape) -> str:
    d = os.path.splitext(OUT_PATH)[0] + "_calib"
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    paths = []
    for i in range(N_CALIB):
        p = os.path.join(d, f"{i:03d}.npy")
        np.save(p, rng.standard_normal(shape).astype(np.float32))
        paths.append(p)
    lst = os.path.join(d, "dataset.txt")
    open(lst, "w").write("\n".join(paths) + "\n")
    return lst


def main() -> int:
    if not os.path.isfile(ONNX_PATH):
        print(f"onnx not found: {ONNX_PATH}")
        return 1
    quant = MODE == "int8"
    rknn = RKNN(verbose=bool(os.environ.get("RKNN_VERBOSE")))
    rknn.config(target_platform="rk3588")
    if rknn.load_onnx(model=ONNX_PATH) != 0:
        print(f"load_onnx failed: {ONNX_PATH}")
        return 1
    ds = make_calib(input_shape(ONNX_PATH)) if quant else None
    if rknn.build(do_quantization=quant, dataset=ds) != 0:
        print(f"build failed: mode={MODE} onnx={ONNX_PATH}")
        return 1
    if rknn.export_rknn(OUT_PATH) != 0:
        print(f"export_rknn failed: {OUT_PATH}")
        return 1
    rknn.release()
    print(f"exported: {OUT_PATH} mode={MODE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
