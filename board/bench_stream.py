"""Streaming throughput on the board with one OS process per worker (no shared GIL).

Usage: python bench_stream.py <model.rknn> <original_image.png> <input_size> <workers_per_core> [nopost]
Per frame and process: resize a fresh copy of the original frame -> RGB -> NPU inference (pinned to one core) -> score -> anomaly map.
Cores 0,1,2 are used round robin. 'nopost' skips the CPU score and map (shows the NPU-bound limit).
Throughput = total frames / slowest process time, all processes start together. Aborts above 85 C.

Defaults follow anomalib: torchvision v2.Resize(antialias=True) and an anomaly map made of a nearest upsample followed by a
33x33 normalized Gaussian (sigma 4, reflect padding) as torch ops. Environment variables select the OpenCV variants, which are
measured as optimizations of the default:
  RESIZE=torchvision|pillow|cv2   (default torchvision; pillow = BILINEAR, numerically equal to torchvision antialias (max 1 level);
                                   cv2 = INTER_AREA, a different filter)
  MAP=torch|cv2|none       (default torch; cv2 = nearest + GaussianBlur with BORDER_REFLECT_101, none = no map)
  TORCH_THREADS=<n>        torch threads per process (default 1, there are already 3 x workers_per_core processes)
  BATCH=<n>                frames per call for models built with rknn_batch_size
  NORESIZE=1               the input file already has the model size, only a copy is made
  RAWMAX=1                 the model returns [dk_0 .. dk_n, xproj] (export/rewrite_raw_out.py), the host takes the channel maximum
"""
import glob
import multiprocessing as mp
import os
import sys
import time

import cv2
import numpy as np

MODEL, IMG_PATH, SIZE, PER_CORE = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
NOPOST = len(sys.argv) > 5 and sys.argv[5] == "nopost"
NORESIZE = os.environ.get("NORESIZE") == "1"
RAWMAX = os.environ.get("RAWMAX") == "1"   # the model returns the kNN conv outputs and xproj, the host takes the channel maximum
RESIZE = os.environ.get("RESIZE", "torchvision")
MAP = os.environ.get("MAP", "torch")
TORCH_THREADS = int(os.environ.get("TORCH_THREADS", "1"))
BATCH = int(os.environ.get("BATCH", "1"))
N_FRAMES, N_WARMUP, ABORT_C = int(os.environ.get("FRAMES", "300")) // BATCH * BATCH, 30, 85.0   # N_FRAMES counts frames, a multiple of BATCH
SIGMA = 4
KSIZE = 2 * int(4.0 * SIGMA + 0.5) + 1   # 33, same rule as anomalib


def max_temp_c() -> float:
    ts = [int(open(p).read()) / 1000.0 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    if not ts:
        raise OSError("no thermal zones readable")
    return max(ts)


def worker(core, barrier, q):
    try:
        _worker(core, barrier, q)
    except (ImportError, ValueError, RuntimeError, OSError) as e:
        # report the failure instead of leaving the parent waiting for a result forever
        q.put(("error", f"worker on core {core} failed: {type(e).__name__}: {e}"))


def _worker(core, barrier, q):
    if RESIZE not in ("torchvision", "pillow", "cv2") or MAP not in ("torch", "cv2", "none"):
        q.put(("error", f"bad RESIZE={RESIZE} or MAP={MAP}"))
        barrier.wait()
        return
    # torch is only loaded when a torch variant is selected (it costs memory in every process).
    # It must be imported before rknnlite: rknnlite 2.5.0 changes the logging level table and torch.fx then fails to import.
    if RESIZE == "torchvision" or MAP == "torch":
        import torch
        import torch.nn.functional as F
        from torchvision.transforms import v2
        torch.set_num_threads(TORCH_THREADS)
    from PIL import Image
    from rknnlite.api import RKNNLite
    cv2.setNumThreads(1)
    masks = {0: RKNNLite.NPU_CORE_0, 1: RKNNLite.NPU_CORE_1, 2: RKNNLite.NPU_CORE_2}
    frame_bgr = cv2.imread(IMG_PATH, cv2.IMREAD_COLOR)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if RESIZE == "torchvision":
        tv_resize = v2.Resize((SIZE, SIZE), antialias=True)
    if MAP == "torch":
        # anomalib GaussianBlur2d: normalized 2D kernel, reflect padding, one conv
        g = torch.exp(-((torch.arange(KSIZE, dtype=torch.float32) - KSIZE // 2) ** 2) / (2.0 * SIGMA ** 2))
        kernel = ((g[:, None] * g[None, :]) / (g.sum() ** 2))[None, None]
    pad = KSIZE // 2
    r = RKNNLite()
    if r.load_rknn(MODEL) != 0 or r.init_runtime(core_mask=masks[core]) != 0:
        q.put(("error", f"cannot init NPU model on core {core}"))
        barrier.wait()
        return
    barrier.wait()
    t0 = None
    warm_calls, calls = -(-N_WARMUP // BATCH), N_FRAMES // BATCH
    for i in range(warm_calls + calls):
        if i == warm_calls:
            t0 = time.perf_counter()
        frames = []
        for _ in range(BATCH):
            if NORESIZE:
                small = frame_rgb.copy()
            elif RESIZE == "torchvision":
                t = torch.from_numpy(frame_rgb.copy()).permute(2, 0, 1)
                small = tv_resize(t).permute(1, 2, 0).contiguous().numpy()
            elif RESIZE == "pillow":
                small = np.asarray(Image.fromarray(frame_rgb).resize((SIZE, SIZE), Image.BILINEAR))
            else:
                small = cv2.cvtColor(cv2.resize(frame_bgr.copy(), (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frames.append(small)
        x = np.ascontiguousarray(np.stack(frames))
        out = r.inference(inputs=[x])
        if not NOPOST:
            if RAWMAX:   # outputs [dk_0 .. dk_n, xproj]: the channel maximum is taken here, not by the CPU ReduceMax inside the runtime
                xp = out[-1]
                m = np.maximum.reduce([o.max(axis=1, keepdims=True) for o in out[:-1]])
            else:
                m, xp = (out[1], out[0]) if out[0].shape[1] > 1 and out[0].shape[2] > 1 else (out[0], out[1])   # xproj has channels and a grid
            if m.shape[0] != BATCH:
                q.put(("error", f"batch mismatch: BATCH={BATCH} m shape={m.shape} xp shape={xp.shape} dtype={xp.dtype}"))
                return
            for b in range(BATCH):
                if xp.shape[1] == 1:   # model returns ||x||^2 directly
                    d2 = xp[b].reshape(-1).astype(np.float32) - m[b].reshape(-1).astype(np.float32)
                else:
                    d2 = (xp[b].astype(np.float32) ** 2).sum(0).reshape(-1) - m[b].reshape(-1).astype(np.float32)
                s = np.sqrt(np.clip(d2, 0, None))
                float(s.max())   # image score
                if MAP == "none":
                    continue
                side = int(round(s.size ** 0.5))
                s2 = s.reshape(side, side)
                if MAP == "torch":
                    up = F.interpolate(torch.from_numpy(s2)[None, None], size=(SIZE, SIZE))   # nearest, as in anomalib
                    F.conv2d(F.pad(up, (pad, pad, pad, pad), mode="reflect"), kernel)
                else:
                    up = cv2.resize(s2, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
                    cv2.GaussianBlur(up, (KSIZE, KSIZE), SIGMA, borderType=cv2.BORDER_REFLECT_101)
    elapsed = time.perf_counter() - t0
    rss_mb = next((int(line.split()[1]) / 1024 for line in open("/proc/self/status") if line.startswith("VmRSS:")), 0.0)
    q.put(("ok", core, N_FRAMES, elapsed, rss_mb))


def main() -> int:
    if max_temp_c() > ABORT_C:
        print(f"ABORT: {max_temp_c():.1f}C before start")
        return 2
    n_proc = 3 * PER_CORE
    ctx = mp.get_context("spawn")
    barrier, q = ctx.Barrier(n_proc), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(i % 3, barrier, q)) for i in range(n_proc)]
    for p in procs:
        p.start()
    results = [q.get() for _ in procs]
    for p in procs:
        p.join()
    errs = [r for r in results if r[0] == "error"]
    if errs:
        print("ERROR:", errs[0][1])
        return 1
    total = sum(r[2] for r in results)
    slowest = max(r[3] for r in results)
    print(f"procs={n_proc} per_core={PER_CORE} nopost={NOPOST} resize={RESIZE if not NORESIZE else 'none'} map={MAP if not NOPOST else 'none'} "
          f"fps={total / slowest:6.1f} ms_per_frame_per_proc={1000.0 * slowest / N_FRAMES:5.1f} temp={max_temp_c():.1f}C "
          f"rss_mb_per_proc={sum(r[4] for r in results) / len(results):.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
