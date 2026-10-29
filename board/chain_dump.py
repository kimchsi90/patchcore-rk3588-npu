"""Low-load board job: shared INT8 backbone -> per-category kNN head (both on the NPU); save m and xproj.

Usage: python3 chain_dump.py <backbone.rknn> <head.rknn> <image_dir> <labels.csv> <out_prefix> [core_mask]
core_mask: 0 (default) | 0_1_2. Sleeps between images, pauses when hot, aborts when too hot.
Writes <out_prefix>_m.npy [N,1024] and <out_prefix>_x.npy [N,D,32,32], and prints mean stage times.
"""
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

BACKBONE, HEAD, IMG_DIR, LABELS, PREFIX = sys.argv[1:6]
CORE = sys.argv[6] if len(sys.argv) > 6 else "0"
SLEEP_S = 0.2
PAUSE_ABOVE_C, RESUME_BELOW_C, ABORT_ABOVE_C = 70.0, 62.0, 85.0
MASKS = {"0": RKNNLite.NPU_CORE_0, "0_1_2": RKNNLite.NPU_CORE_0_1_2}


def max_temp_c() -> float:
    ts = [int(open(p).read()) / 1000.0 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    if not ts:
        raise OSError("no thermal zones readable")
    return max(ts)


def load(path):
    r = RKNNLite()
    if r.load_rknn(path) != 0 or r.init_runtime(core_mask=MASKS[CORE]) != 0:
        raise RuntimeError(f"cannot init NPU model: {path} core={CORE}")
    return r


def main() -> int:
    names = [r[0] for r in list(csv.reader(open(LABELS)))[1:]]
    bb, hd = load(BACKBONE), load(HEAD)
    ms, xs, t_bb, t_hd = [], [], [], []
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
        bgr = cv2.imread(os.path.join(IMG_DIR, f"{name}.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"cannot read image: {name}")
            return 1
        x = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[None])
        a = time.perf_counter()
        e = bb.inference(inputs=[x])
        b = time.perf_counter()
        if e is None or e[0].ndim != 4:
            print(f"backbone output invalid for {name}: {None if e is None else (e[0].shape, e[0].dtype)}")
            return 1
        out = hd.inference(inputs=[np.ascontiguousarray(e[0], dtype=np.float32)], data_format="nchw")
        c = time.perf_counter()
        if out is None or len(out) != 2:
            print(f"head output invalid for {name}: emb shape={e[0].shape} dtype={e[0].dtype}")
            return 1
        m, xp = (out[0], out[1]) if out[0].size < out[1].size else (out[1], out[0])
        ms.append(m.reshape(-1).astype(np.float32))
        xs.append(xp[0].astype(np.float32))
        t_bb.append((b - a) * 1e3)
        t_hd.append((c - b) * 1e3)
        time.sleep(SLEEP_S)
    np.save(PREFIX + "_m.npy", np.stack(ms))
    np.save(PREFIX + "_x.npy", np.stack(xs))
    print(f"done: n={len(names)} m={np.stack(ms).shape} x={np.stack(xs).shape} "
          f"backbone_ms={np.mean(t_bb):.1f} head_ms={np.mean(t_hd):.1f} temp_now={max_temp_c():.1f}C")
    bb.release()
    hd.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
