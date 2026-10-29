"""Low-load board job: run the NPU on test images and save embeddings; kNN is done on the PC.

Usage: python3 dump_embeddings.py <model.rknn> <image_dir> <labels.csv> <out.npy>
Uses NPU core 0 only, sleeps between images, pauses when hot and aborts when too hot.
"""
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

MODEL, IMG_DIR, LABELS, OUT = sys.argv[1:5]
SLEEP_S = 0.5
PAUSE_ABOVE_C = 70.0
RESUME_BELOW_C = 62.0
ABORT_ABOVE_C = 85.0


def max_temp_c() -> float:
    temps = []
    for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        with open(p) as f:
            temps.append(int(f.read().strip()) / 1000.0)
    if not temps:
        raise OSError("no thermal zones readable under /sys/class/thermal")
    return max(temps)


def main() -> int:
    names = [r[0] for r in list(csv.reader(open(LABELS)))[1:]]
    rknn = RKNNLite()
    if rknn.load_rknn(MODEL) != 0:
        print(f"load_rknn failed: {MODEL}")
        return 1
    if rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
        print("init_runtime failed: core_mask=NPU_CORE_0")
        return 1

    out = None
    for i, name in enumerate(names):
        t = max_temp_c()
        if t > ABORT_ABOVE_C:
            print(f"ABORT: {t:.1f}C > {ABORT_ABOVE_C}C at image {i}/{len(names)}")
            return 2
        while t > PAUSE_ABOVE_C:
            print(f"hot {t:.1f}C, pausing at image {i}")
            time.sleep(10)
            t = max_temp_c()
            if t > ABORT_ABOVE_C:
                print(f"ABORT: {t:.1f}C while paused")
                return 2
            if t < RESUME_BELOW_C:
                break

        path = os.path.join(IMG_DIR, f"{name}.png")
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"cannot read image: {path}")
            return 1
        x = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[None])
        res = rknn.inference(inputs=[x])
        if res is None:
            print(f"inference returned None: input shape={x.shape} dtype={x.dtype} image={name}")
            return 1
        e = res[0]
        if out is None:
            out = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float32, shape=(len(names),) + e.shape[1:])
        out[i] = e[0]
        if i % 10 == 0:
            print(f"{i}/{len(names)} temp={t:.1f}C emb={e.shape} {e.dtype}")
        time.sleep(SLEEP_S)

    out.flush()
    print(f"done: {OUT} shape={out.shape} max_temp_now={max_temp_c():.1f}C")
    rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
