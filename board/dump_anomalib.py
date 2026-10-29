"""Run the full anomalib PatchCore RKNN model (outputs pred_score and anomaly_map) on the test images and save the outputs.

Usage: python3 dump_anomalib.py <model.rknn> <image_dir> <labels.csv> <out_prefix> [core_mask auto|0|0_1_2]
Writes <out_prefix>_score.npy [N] and <out_prefix>_map.npy [N,H,W] (float16), prints the mean inference time per image.
Low load: one process, sleeps between images, pauses when hot and aborts when too hot.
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
CORE = sys.argv[5] if len(sys.argv) > 5 else "auto"
MASKS = {"auto": RKNNLite.NPU_CORE_AUTO, "0": RKNNLite.NPU_CORE_0, "0_1_2": RKNNLite.NPU_CORE_0_1_2}
SLEEP_S = 0.3
PAUSE_ABOVE_C, RESUME_BELOW_C, ABORT_ABOVE_C = 70.0, 62.0, 85.0


def max_temp_c() -> float:
    ts = [int(open(p).read()) / 1000.0 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    if not ts:
        raise OSError("no thermal zones readable")
    return max(ts)


def main() -> int:
    names = [r[0] for r in list(csv.reader(open(LABELS)))[1:]]
    rk = RKNNLite()
    if rk.load_rknn(MODEL) != 0 or rk.init_runtime(core_mask=MASKS[CORE]) != 0:
        print(f"cannot init model: {MODEL} core_mask={CORE}")
        return 1
    scores, maps, times = [], [], []
    for i, name in enumerate(names):
        t = max_temp_c()
        if t > ABORT_ABOVE_C:
            print(f"ABORT: {t:.1f}C at image {i}/{len(names)}")
            return 2
        while t > PAUSE_ABOVE_C:
            time.sleep(10)
            t = max_temp_c()
            if t > ABORT_ABOVE_C:
                print(f"ABORT: {t:.1f}C while paused")
                return 2
            if t < RESUME_BELOW_C:
                break
        bgr = cv2.imread(os.path.join(IMG_DIR, f"{name}.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"cannot read image: {name}")
            return 1
        x = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[None])
        t0 = time.perf_counter()
        out = rk.inference(inputs=[x])
        times.append((time.perf_counter() - t0) * 1e3)
        if out is None or len(out) != 2:
            print(f"bad outputs for {name}: {None if out is None else [o.shape for o in out]}")
            return 1
        # pred_score is the scalar output, anomaly_map has H*W elements
        a, b = out
        s, m = (a, b) if a.size < b.size else (b, a)
        scores.append(float(s.reshape(-1)[0]))
        maps.append(m.reshape(m.shape[-2], m.shape[-1]).astype(np.float16))
        time.sleep(SLEEP_S)
    np.save(OUT + "_score.npy", np.array(scores, np.float32))
    np.save(OUT + "_map.npy", np.stack(maps))
    t = np.array(times[3:])
    print(f"\ndone: n={len(names)} infer_ms mean={t.mean():.1f} p50={np.percentile(t, 50):.1f} min={t.min():.1f} max={t.max():.1f} "
          f"out_dtype={out[0].dtype} temp_now={max_temp_c():.1f}C", flush=True)
    rk.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
