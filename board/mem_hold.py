"""Hold an RKNN model and run inference on random input until a deadline, for memory measurements.

Usage: python mem_hold.py <model.rknn> <N,H,W,C,f32|u8> <core 0|1|2|auto> <seconds>
"""
import sys
import time

import numpy as np
from rknnlite.api import RKNNLite


def main() -> int:
    model, shape, core, secs = sys.argv[1], sys.argv[2].split(","), sys.argv[3], float(sys.argv[4])
    n, h, w, c = (int(v) for v in shape[:4])
    dtype = np.float32 if shape[4] == "f32" else np.uint8
    rk = RKNNLite()
    if rk.load_rknn(model) != 0:
        print(f"load_rknn failed: {model}")
        return 1
    mask = {"0": RKNNLite.NPU_CORE_0, "1": RKNNLite.NPU_CORE_1, "2": RKNNLite.NPU_CORE_2, "auto": RKNNLite.NPU_CORE_AUTO}[core]
    if rk.init_runtime(core_mask=mask) != 0:
        print("init_runtime failed")
        return 1
    x = np.ascontiguousarray((np.random.rand(n, h, w, c) * (1.0 if dtype == np.float32 else 255)).astype(dtype))
    end = time.time() + secs
    while time.time() < end:
        out = rk.inference(inputs=[x])
        if out is None:
            print(f"inference returned None: input shape={x.shape} dtype={x.dtype}")
            return 1
    rk.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
