"""Low-load board job for the full NPU graph: save m and xproj for each test image (kNN done on the NPU).

Usage: python3 dump_full.py <model.rknn> <image_dir> <labels.csv> <out_prefix>
Core 0 only, sleeps between images, pauses when hot and aborts when too hot.
"""
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

MODEL, IMG_DIR, LABELS, PREFIX = sys.argv[1:5]
SLEEP_S = 0.3
PAUSE_ABOVE_C, RESUME_BELOW_C, ABORT_ABOVE_C = 70.0, 62.0, 85.0


def max_temp_c() -> float:
    ts = [int(open(p).read()) / 1000.0 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    if not ts:
        raise OSError("no thermal zones readable")
    return max(ts)


def main() -> int:
    names = [r[0] for r in list(csv.reader(open(LABELS)))[1:]]
    rknn = RKNNLite()
    if rknn.load_rknn(MODEL) != 0:
        print(f"load_rknn failed: {MODEL}")
        return 1
    if rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
        print("init_runtime failed: core_mask=NPU_CORE_0")
        return 1
    ms, xs = [], []
    for i, name in enumerate(names):
        t = max_temp_c()
        while t > PAUSE_ABOVE_C:
            if t > ABORT_ABOVE_C:
                print(f"ABORT: {t:.1f}C at image {i}")
                return 2
            time.sleep(10)
            t = max_temp_c()
            if t < RESUME_BELOW_C:
                break
        path = os.path.join(IMG_DIR, f"{name}.png")
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"cannot read image: {path}")
            return 1
        out = rknn.inference(inputs=[np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[None])])
        if out is None or len(out) < 2 or (os.environ.get("RAWMAX") != "1" and len(out) != 2):   # raw models return one tensor per kNN chunk plus xproj
            print(f"bad outputs for {name}")
            return 1
        if os.environ.get("RAWMAX") == "1":   # outputs [t_0 .. t_n, xproj]: the channel maximum is taken here (export/rewrite_raw_out.py)
            xp = out[-1]
            m = np.maximum.reduce([o.max(axis=1, keepdims=True) for o in out[:-1]])
        else:
            m, xp = (out[1], out[0]) if out[0].shape[1] > 1 and out[0].shape[2] > 1 else (out[0], out[1])   # xproj has channels and a grid
        ms.append(m.reshape(-1).astype(np.float32))
        xs.append(xp[0].astype(np.float32))
        time.sleep(SLEEP_S)
    np.save(PREFIX + "_m.npy", np.stack(ms))
    np.save(PREFIX + "_x.npy", np.stack(xs))
    print(f"done: m={np.stack(ms).shape} x={np.stack(xs).shape} temp_now={max_temp_c():.1f}C")
    rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
