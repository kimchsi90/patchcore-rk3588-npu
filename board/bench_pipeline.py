"""Per-stage timing of the whole inspection chain on the board, from a raw frame to the final decision.

Usage: python3 bench_pipeline.py <model.rknn> <original_image.png> [core_mask] [n_runs]
A fresh copy of the frame is made every loop (stands in for a camera DMA write, not counted).
Stages: resize, color convert, NPU (input copy + backbone + PCA + kNN + output copy),
CPU score, anomaly map (upsample + blur, optional), decision. Aborts above 85 C.
"""
import glob
import sys
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

MODEL, IMG_PATH = sys.argv[1], sys.argv[2]
CORE = sys.argv[3] if len(sys.argv) > 3 else "0_1_2"
N_RUNS = int(sys.argv[4]) if len(sys.argv) > 4 else 50
N_WARMUP = 5
ABORT_C = 85.0
THRESHOLD = 20.0  # placeholder; a real threshold comes from validation scores
MASKS = {"auto": RKNNLite.NPU_CORE_AUTO, "0": RKNNLite.NPU_CORE_0,
         "0_1": RKNNLite.NPU_CORE_0_1, "0_1_2": RKNNLite.NPU_CORE_0_1_2}


def max_temp_c() -> float:
    ts = [int(open(p).read()) / 1000.0 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    if not ts:
        raise OSError("no thermal zones readable")
    return max(ts)


def stats(a):
    a = np.asarray(a)
    return f"mean={a.mean():6.2f} p50={np.percentile(a, 50):6.2f} p99={np.percentile(a, 99):6.2f}"


def main() -> int:
    t0 = time.perf_counter()
    frame_src = cv2.imread(IMG_PATH, cv2.IMREAD_COLOR)
    t_read = (time.perf_counter() - t0) * 1e3
    if frame_src is None:
        print(f"cannot read image: {IMG_PATH}")
        return 1
    rknn = RKNNLite()
    if rknn.load_rknn(MODEL) != 0:
        print(f"load_rknn failed: {MODEL}")
        return 1
    if rknn.init_runtime(core_mask=MASKS[CORE]) != 0:
        print(f"init_runtime failed: core_mask={CORE}")
        return 1

    names = ["resize_area", "to_rgb", "npu", "score", "decision", "anomaly_map", "resize_linear(ref)"]
    t = {k: [] for k in names}
    for i in range(N_WARMUP + N_RUNS):
        temp = max_temp_c()
        if temp > ABORT_C:
            print(f"ABORT: {temp:.1f}C at run {i}")
            return 2
        frame = frame_src.copy()

        a = time.perf_counter()
        small = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
        b = time.perf_counter()
        x = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)[None])
        c = time.perf_counter()
        out = rknn.inference(inputs=[x])
        d = time.perf_counter()
        if out is None or len(out) != 2:
            print(f"bad outputs: {None if out is None else [(o.shape, o.dtype) for o in out]}")
            return 1
        m, xp = (out[0], out[1]) if out[0].size < out[1].size else (out[1], out[0])
        d2 = (xp.astype(np.float32) ** 2).sum(1).reshape(-1) - m.reshape(-1).astype(np.float32)
        s = np.sqrt(np.clip(d2, 0, None)).reshape(xp.shape[-2:])
        score = float(s.max())
        e = time.perf_counter()
        is_defect = score > THRESHOLD
        f = time.perf_counter()
        amap = cv2.GaussianBlur(cv2.resize(s.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST),
                                (33, 33), 4)
        g = time.perf_counter()
        cv2.resize(frame_src.copy(), (256, 256), interpolation=cv2.INTER_LINEAR)
        h = time.perf_counter()

        if i >= N_WARMUP:
            for k, v in zip(names, [b - a, c - b, d - c, e - d, f - e, g - f, h - g]):
                t[k].append(v * 1e3)

    print(f"model={MODEL.split('/')[-1]} core={CORE} frame={frame_src.shape} png_decode_ms(not counted)={t_read:.1f} "
          f"is_defect={is_defect} score={score:.2f} amap={amap.shape}")
    for k in names:
        print(f"{k:20s} {stats(t[k])}")
    core = np.array(t["resize_area"]) + np.array(t["to_rgb"]) + np.array(t["npu"]) + np.array(t["score"]) + np.array(t["decision"])
    full = core + np.array(t["anomaly_map"])
    print(f"{'TOTAL score only':20s} {stats(core)}  fps={1000.0 / core.mean():.1f}")
    print(f"{'TOTAL + anomaly map':20s} {stats(full)}  fps={1000.0 / full.mean():.1f}  temp_end={max_temp_c():.1f}C")
    rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
