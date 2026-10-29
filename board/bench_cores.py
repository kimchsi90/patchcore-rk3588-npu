"""Throughput of one model: all NPU cores on one frame vs one worker per core (3 frames in flight).

Usage: python3 bench_cores.py <model.rknn> <original_image.png> <input_size>
Pipeline: resize thread(s) on the CPU -> queue -> NPU worker(s) -> score. Aborts above 85 C.
fps = frames/s after a warmup; compute_ms = mean time one worker spends per frame (inference + score).
"""
import glob
import queue
import sys
import threading
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

MODEL, IMG_PATH, SIZE = sys.argv[1], sys.argv[2], int(sys.argv[3])
N_FRAMES, SKIP, ABORT_C = 400, 40, 85.0
INTERP = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR}
CORES = {0: RKNNLite.NPU_CORE_0, 1: RKNNLite.NPU_CORE_1, 2: RKNNLite.NPU_CORE_2, "all": RKNNLite.NPU_CORE_0_1_2}


def max_temp_c() -> float:
    ts = [int(open(p).read()) / 1000.0 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    if not ts:
        raise OSError("no thermal zones readable")
    return max(ts)


def run(frame_src, interp, cores, n_resize):
    workers = []
    for c in cores:
        r = RKNNLite()
        if r.load_rknn(MODEL) != 0 or r.init_runtime(core_mask=CORES[c]) != 0:
            raise RuntimeError(f"cannot init NPU worker core={c}")
        workers.append(r)
    q = queue.Queue(maxsize=4)
    lock = threading.Lock()
    done, busy, counter = [], [], [0]

    def producer():
        while True:
            with lock:
                i = counter[0]
                counter[0] += 1
            if i >= N_FRAMES:
                return
            small = cv2.resize(frame_src.copy(), (SIZE, SIZE), interpolation=interp)
            q.put((i, np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)[None])))

    def consumer(rknn):
        while True:
            item = q.get()
            if item is None:
                return
            i, x = item
            t0 = time.perf_counter()
            out = rknn.inference(inputs=[x])
            m, xp = (out[0], out[1]) if out[0].size < out[1].size else (out[1], out[0])
            d2 = (xp.astype(np.float32) ** 2).sum(1).reshape(-1) - m.reshape(-1).astype(np.float32)
            float(np.sqrt(np.clip(d2, 0, None)).max())
            t1 = time.perf_counter()
            with lock:
                done.append((i, t1))
                busy.append(t1 - t0)

    prods = [threading.Thread(target=producer) for _ in range(n_resize)]
    cons = [threading.Thread(target=consumer, args=(w,)) for w in workers]
    for t in cons + prods:
        t.start()
    for t in prods:
        t.join()
    for _ in cons:
        q.put(None)
    for t in cons:
        t.join()
    for w in workers:
        w.release()
    done.sort()
    kept = done[SKIP:]
    fps = (len(kept) - 1) / (kept[-1][1] - kept[0][1])
    return fps, float(np.mean(busy[SKIP:]) * 1e3)


def main() -> int:
    frame_src = cv2.imread(IMG_PATH, cv2.IMREAD_COLOR)
    if frame_src is None:
        print(f"cannot read image: {IMG_PATH}")
        return 1
    configs = [
        ("1 worker, all cores   ", "area", ["all"], 1),
        ("3 workers, core 0/1/2 ", "area", [0, 1, 2], 2),
        ("3 workers, core 0/1/2 ", "linear", [0, 1, 2], 2),
    ]
    for label, name, cores, nres in configs:
        t = max_temp_c()
        if t > ABORT_C:
            print(f"ABORT: {t:.1f}C")
            return 2
        fps, comp = run(frame_src, INTERP[name], cores, nres)
        print(f"{label} resize={name:6s} fps={fps:6.1f} compute_ms_per_frame={comp:5.1f} temp={max_temp_c():.1f}C")
    return 0


if __name__ == "__main__":
    sys.exit(main())
