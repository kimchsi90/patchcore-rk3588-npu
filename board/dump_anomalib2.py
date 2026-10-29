"""Run the RKNN model built from anomalib's default ONNX export on the test images and save the outputs.

Usage: python dump_anomalib2.py <model.rknn> <image_dir> <labels.csv> <out_prefix>
The exported graph holds the normalization and the post-processing and is fixed to a batch of 2: input float32 [2,256,256,3] NHWC in [0, 1],
outputs pred_score [2], pred_label [2], anomaly_map [2,1,256,256], pred_mask [2,1,256,256]. Images are processed in pairs, an odd last image
is paired with itself. Writes <out_prefix>_score.npy [N] and <out_prefix>_map.npy [N,H,W] (float32), prints the inference time per image.
Low load: one process, sleeps between calls, pauses when hot and aborts when too hot.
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
    if rk.load_rknn(MODEL) != 0 or rk.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) != 0:
        print(f"cannot init model: {MODEL}")
        return 1
    scores, maps, times = [], [], []
    for i in range(0, len(names), 2):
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
        batch = names[i:i + 2]
        n_real = len(batch)
        if n_real == 1:
            batch = batch * 2
        frames = []
        for name in batch:
            bgr = cv2.imread(os.path.join(IMG_DIR, f"{name}.png"), cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"cannot read image: {name}")
                return 1
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
        x = np.ascontiguousarray(np.stack(frames))
        t0 = time.perf_counter()
        out = rk.inference(inputs=[x])
        times.append((time.perf_counter() - t0) * 1e3 / 2.0)   # per image
        if out is None or len(out) != 4 or out[0].size != 2 or out[2].shape[0] != 2:
            print(f"bad outputs for {batch}: {None if out is None else [o.shape for o in out]} input shape={x.shape} dtype={x.dtype}")
            return 1
        scores.extend(out[0].reshape(-1)[:n_real].astype(np.float32).tolist())
        maps.extend(out[2][:n_real, 0].astype(np.float32))
        time.sleep(SLEEP_S)
    np.save(OUT + "_score.npy", np.array(scores, np.float32))
    np.save(OUT + "_map.npy", np.stack(maps))
    t = np.array(times[2:])
    print(f"\ndone: n={len(names)} infer_ms_per_image mean={t.mean():.1f} p50={np.percentile(t, 50):.1f} min={t.min():.1f} max={t.max():.1f} "
          f"temp_now={max_temp_c():.1f}C", flush=True)
    rk.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
