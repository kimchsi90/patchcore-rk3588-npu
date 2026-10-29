"""Per-stage timing of the two-model chain: shared INT8 backbone -> per-category fp16 kNN head.

Usage: python3 bench_chain.py <backbone.rknn> <head.rknn> <image.png> [core_mask] [n_runs]
Stages: backbone (inference + output to numpy), copy (float32 contiguous), head (inference), score (CPU).
Aborts above 85 C.
"""
import glob
import sys
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

BACKBONE, HEAD, IMG = sys.argv[1:4]
CORE = sys.argv[4] if len(sys.argv) > 4 else "0_1_2"
N_RUNS = int(sys.argv[5]) if len(sys.argv) > 5 else 40
N_WARMUP = 5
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


def stats(a):
    a = np.asarray(a)
    return f"mean={a.mean():6.2f} p50={np.percentile(a, 50):6.2f} p99={np.percentile(a, 99):6.2f}"


def main() -> int:
    bgr = cv2.imread(IMG, cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"cannot read image: {IMG}")
        return 1
    x = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[None])
    bb, hd = load(BACKBONE), load(HEAD)
    t = {"backbone": [], "copy": [], "head": [], "score": []}
    for i in range(N_WARMUP + N_RUNS):
        if max_temp_c() > 85.0:
            print(f"ABORT: {max_temp_c():.1f}C at run {i}")
            return 2
        a = time.perf_counter()
        e = bb.inference(inputs=[x])
        b = time.perf_counter()
        emb = np.ascontiguousarray(e[0], dtype=np.float32)
        c = time.perf_counter()
        out = hd.inference(inputs=[emb], data_format="nchw")
        d = time.perf_counter()
        m, xp = (out[0], out[1]) if out[0].size < out[1].size else (out[1], out[0])
        d2 = (xp.astype(np.float32) ** 2).sum(1).reshape(-1) - m.reshape(-1).astype(np.float32)
        score = float(np.sqrt(np.clip(d2, 0, None)).max())
        f = time.perf_counter()
        if i >= N_WARMUP:
            for k, v in zip(t, (b - a, c - b, d - c, f - d)):
                t[k].append(v * 1e3)
    tot = sum(np.array(v) for v in t.values())
    print(f"core={CORE} emb={e[0].shape} {e[0].dtype} head_out m={m.shape} x={xp.shape}")
    for k, v in t.items():
        print(f"{k:9s} {stats(v)}")
    print(f"{'total':9s} {stats(tot)} fps={1000.0 / tot.mean():.1f} score={score:.2f} temp_end={max_temp_c():.1f}C")
    bb.release()
    hd.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
