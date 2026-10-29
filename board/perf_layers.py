"""Per-layer NPU profile of a .rknn on the board (a few inferences, single core, low load).

Usage: python3 perf_layers.py <model.rknn> <image.png>
"""
import sys

import cv2
import numpy as np
from rknn.api import RKNN

MODEL, IMG = sys.argv[1], sys.argv[2]


def main() -> int:
    img = cv2.imread(IMG, cv2.IMREAD_COLOR)
    if img is None:
        print(f"cannot read image: {IMG}")
        return 1
    x = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[None])
    rknn = RKNN(verbose=False)
    if rknn.load_rknn(MODEL) != 0:
        print(f"load_rknn failed: {MODEL}")
        return 1
    if rknn.init_runtime(core_mask=RKNN.NPU_CORE_0, perf_debug=True) != 0:
        print("init_runtime failed: perf_debug=True core_mask=NPU_CORE_0")
        return 1
    out = rknn.inference(inputs=[x], data_format="nhwc")
    if out is None:
        print(f"inference returned None: input shape={x.shape} dtype={x.dtype}")
        return 1
    print(f"output shape={out[0].shape} dtype={out[0].dtype}")
    rknn.eval_perf()
    rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
