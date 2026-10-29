"""Board benchmark for the full NPU graph (backbone + PCA + kNN on the NPU).

Usage: python3 bench_full.py <model.rknn> <image.png> [core_mask] [n_runs]
Stages: npu (inference incl. output copy), post (CPU: ||x||^2, sqrt, max). Aborts above 85 C.
"""
import glob
import sys
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

MODEL, IMG_PATH = sys.argv[1], sys.argv[2]
CORE = sys.argv[3] if len(sys.argv) > 3 else "0_1_2"
N_RUNS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
N_WARMUP = 5
ABORT_C = 85.0
MASKS = {"auto": RKNNLite.NPU_CORE_AUTO, "0": RKNNLite.NPU_CORE_0,
         "0_1": RKNNLite.NPU_CORE_0_1, "0_1_2": RKNNLite.NPU_CORE_0_1_2}


def max_temp_c() -> float:
    ts = [int(open(p).read()) / 1000.0 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    if not ts:
        raise OSError("no thermal zones readable")
    return max(ts)


def stats(a):
    a = np.asarray(a)
    return f"mean={a.mean():.2f} p50={np.percentile(a, 50):.2f} p99={np.percentile(a, 99):.2f}"


def main() -> int:
    img = cv2.imread(IMG_PATH, cv2.IMREAD_COLOR)
    if img is None:
        print(f"cannot read image: {IMG_PATH}")
        return 1
    x = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[None])
    rknn = RKNNLite()
    if rknn.load_rknn(MODEL) != 0:
        print(f"load_rknn failed: {MODEL}")
        return 1
    if rknn.init_runtime(core_mask=MASKS[CORE]) != 0:
        print(f"init_runtime failed: core_mask={CORE}")
        return 1

    npu_ms, post_ms = [], []
    for i in range(N_WARMUP + N_RUNS):
        t = max_temp_c()
        if t > ABORT_C:
            print(f"ABORT: {t:.1f}C at run {i}")
            return 2
        t0 = time.perf_counter()
        out = rknn.inference(inputs=[x])
        t1 = time.perf_counter()
        if out is None or len(out) != 2:
            print(f"bad outputs: {None if out is None else [(o.shape, o.dtype) for o in out]}")
            return 1
        m, xp = (out[0], out[1]) if out[0].size < out[1].size else (out[1], out[0])
        d2 = (xp.astype(np.float32) ** 2).sum(1).reshape(-1) - m.reshape(-1).astype(np.float32)
        score = float(np.sqrt(np.clip(d2, 0, None)).max())
        t2 = time.perf_counter()
        if i >= N_WARMUP:
            npu_ms.append((t1 - t0) * 1e3)
            post_ms.append((t2 - t1) * 1e3)
    tot = np.array(npu_ms) + np.array(post_ms)
    print(f"model={MODEL.split('/')[-1]} core={CORE} m={m.shape} {m.dtype} xproj={xp.shape} {xp.dtype}")
    print(f"npu_ms   {stats(npu_ms)}")
    print(f"post_ms  {stats(post_ms)}")
    print(f"total_ms {stats(tot)} fps={1000.0 / tot.mean():.1f} score={score:.3f} temp_end={max_temp_c():.1f}C")
    rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
