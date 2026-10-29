"""Board speed tests: resize variants, and threaded pipelines (resize thread(s) -> NPU worker(s)).

Usage: python3 bench_throughput.py <model.rknn> <original_image.png>
Tests only speed (the score is computed but not evaluated). Aborts above 85 C.
"""
import glob
import queue
import sys
import threading
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

MODEL, IMG_PATH = sys.argv[1], sys.argv[2]
N_FRAMES = 300
SKIP = 30
ABORT_C = 85.0
INTERP = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}
CORES = {0: RKNNLite.NPU_CORE_0, 1: RKNNLite.NPU_CORE_1, 2: RKNNLite.NPU_CORE_2, "all": RKNNLite.NPU_CORE_0_1_2}


def max_temp_c() -> float:
    ts = [int(open(p).read()) / 1000.0 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    if not ts:
        raise OSError("no thermal zones readable")
    return max(ts)


def resize_table(frame_src):
    print("== resize 900x900 -> 256x256 (ms, mean of 100)")
    for threads in (1, 4, 8):
        cv2.setNumThreads(threads)
        row = []
        for name, flag in INTERP.items():
            ts = []
            for _ in range(100):
                f = frame_src.copy()
                a = time.perf_counter()
                cv2.resize(f, (256, 256), interpolation=flag)
                ts.append((time.perf_counter() - a) * 1e3)
            row.append(f"{name}={np.mean(ts[10:]):.2f}")
        print(f"cv2 threads={threads}: " + "  ".join(row))
    cv2.setNumThreads(0)


def load_workers(cores):
    workers = []
    for c in cores:
        r = RKNNLite()
        if r.load_rknn(MODEL) != 0 or r.init_runtime(core_mask=CORES[c]) != 0:
            raise RuntimeError(f"cannot init NPU worker core={c}")
        workers.append(r)
    return workers


def run_pipeline(frame_src, interp, cores, n_resize_threads):
    workers = load_workers(cores)
    q = queue.Queue(maxsize=4)
    done = []
    lock = threading.Lock()
    next_i = [0]

    def producer():
        while True:
            with lock:
                i = next_i[0]
                next_i[0] += 1
            if i >= N_FRAMES:
                return
            t_in = time.perf_counter()
            small = cv2.resize(frame_src.copy(), (256, 256), interpolation=interp)
            x = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)[None])
            q.put((i, t_in, x))

    def consumer(rknn):
        while True:
            item = q.get()
            if item is None:
                return
            i, t_in, x = item
            out = rknn.inference(inputs=[x])
            m, xp = (out[0], out[1]) if out[0].size < out[1].size else (out[1], out[0])
            d2 = (xp.astype(np.float32) ** 2).sum(1).reshape(-1) - m.reshape(-1).astype(np.float32)
            float(np.sqrt(np.clip(d2, 0, None)).max())
            now = time.perf_counter()
            with lock:
                done.append((i, now, now - t_in))

    prods = [threading.Thread(target=producer) for _ in range(n_resize_threads)]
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
    span = kept[-1][1] - kept[0][1]
    fps = (len(kept) - 1) / span
    lat = np.array([d[2] for d in kept]) * 1e3
    return fps, lat.mean(), np.percentile(lat, 99)


def main() -> int:
    frame_src = cv2.imread(IMG_PATH, cv2.IMREAD_COLOR)
    if frame_src is None:
        print(f"cannot read image: {IMG_PATH}")
        return 1
    resize_table(frame_src)
    print("== pipelines (fps = frames/s, latency = frame in -> score out)")
    configs = [
        ("sequential-like: 1 resize thr -> NPU all-cores x1", "linear", ["all"], 1),
        ("1 resize thr -> NPU all-cores x1", "area", ["all"], 1),
        ("1 resize thr -> NPU all-cores x1", "linear", ["all"], 1),
        ("2 resize thr -> NPU core0,1,2 (3 workers)", "linear", [0, 1, 2], 2),
        ("2 resize thr -> NPU core0,1,2 (3 workers)", "area", [0, 1, 2], 2),
        ("1 resize thr -> NPU core0 only", "linear", [0], 1),
    ]
    for label, interp_name, cores, nrs in configs:
        t = max_temp_c()
        if t > ABORT_C:
            print(f"ABORT: {t:.1f}C")
            return 2
        fps, lat, p99 = run_pipeline(frame_src, INTERP[interp_name], cores, nrs)
        print(f"{label:50s} interp={interp_name:7s} fps={fps:6.1f} latency_mean={lat:6.1f}ms p99={p99:6.1f}ms temp={max_temp_c():.1f}C")
    return 0


if __name__ == "__main__":
    sys.exit(main())
