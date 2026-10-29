"""Speed of the full anomalib RKNN model: original frame -> resize (torchvision, the anomalib default) -> NPU model (score + anomaly map).

Usage: python bench_full_model.py <model.rknn> <original_image.png> <input_size> [runs]
One process, NPU core auto, one frame at a time, torch default thread count (baseline latency protocol).
The model outputs pred_score and anomaly_map, so the score and the map need no CPU work here.
"""
import sys
import time

import cv2
import numpy as np
# torch must be imported before rknnlite: rknnlite 2.5.0 changes the logging level table and torch.fx then fails to import
import torch
from torchvision.transforms import v2
from rknnlite.api import RKNNLite

MODEL, IMG, SIZE = sys.argv[1], sys.argv[2], int(sys.argv[3])
RUNS = int(sys.argv[4]) if len(sys.argv) > 4 else 20
WARM = 3


def main() -> int:
    src = cv2.imread(IMG, cv2.IMREAD_COLOR)
    if src is None:
        print(f"cannot read image: {IMG}")
        return 1
    rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
    resize = v2.Resize((SIZE, SIZE), antialias=True)
    rk = RKNNLite()
    if rk.load_rknn(MODEL) != 0 or rk.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) != 0:
        print(f"cannot init model: {MODEL}")
        return 1
    pre, inf = [], []
    for i in range(WARM + RUNS):
        t0 = time.perf_counter()
        t = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
        x = np.ascontiguousarray(resize(t).permute(1, 2, 0).contiguous().numpy()[None])
        t1 = time.perf_counter()
        out = rk.inference(inputs=[x])
        t2 = time.perf_counter()
        if out is None:
            print(f"inference returned None: input shape={x.shape} dtype={x.dtype}")
            return 1
        if i >= WARM:
            pre.append((t1 - t0) * 1e3)
            inf.append((t2 - t1) * 1e3)
    tot = np.array(pre) + np.array(inf)
    print(f"\npre_ms={np.mean(pre):.2f} infer_ms={np.mean(inf):.1f} total_ms={tot.mean():.1f} fps={1000.0 / tot.mean():.3f}", flush=True)
    rk.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
