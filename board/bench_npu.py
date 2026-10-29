"""Board benchmark: NPU backbone time and CPU kNN time per image.

Usage: python3 bench_npu.py <model.rknn> <memory_bank.npy> <image.png> [core_mask] [n_runs]
core_mask: auto | 0 | 0_1 | 0_1_2
"""
import sys
import time

import cv2
import numpy as np
import torch
from rknnlite.api import RKNNLite

MODEL, BANK_PATH, IMG_PATH = sys.argv[1], sys.argv[2], sys.argv[3]
CORE = sys.argv[4] if len(sys.argv) > 4 else "auto"
N_RUNS = int(sys.argv[5]) if len(sys.argv) > 5 else 30
RESIZE_TO = int(sys.argv[6]) if len(sys.argv) > 6 else 0  # model input size; 0 = image is already that size
N_WARMUP = 5
MASKS = {"auto": RKNNLite.NPU_CORE_AUTO, "0": RKNNLite.NPU_CORE_0,
         "0_1": RKNNLite.NPU_CORE_0_1, "0_1_2": RKNNLite.NPU_CORE_0_1_2}


def knn_min_dist(emb: torch.Tensor, bank: torch.Tensor, bank_sq: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbor L2 distance of each patch to the memory bank, via matmul."""
    d2 = (emb * emb).sum(1, keepdim=True) - 2.0 * emb @ bank.T + bank_sq[None, :]
    return d2.min(1).values.clamp_min(0).sqrt()


def stats(a):
    a = np.asarray(a)
    return f"mean={a.mean():.2f} p50={np.percentile(a, 50):.2f} p99={np.percentile(a, 99):.2f}"


def main() -> int:
    if CORE not in MASKS:
        print(f"bad core_mask: {CORE}")
        return 1
    img = cv2.imread(IMG_PATH, cv2.IMREAD_COLOR)
    if img is None:
        print(f"cannot read image: {IMG_PATH}")
        return 1
    frame_src = img  # BGR original, resized inside the loop when RESIZE_TO is set
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = np.ascontiguousarray(img[None])  # [1,H,W,3] uint8
    bank = torch.from_numpy(np.load(BANK_PATH))
    if bank.dtype != torch.float32 or bank.ndim != 2:
        print(f"bad memory bank: shape={tuple(bank.shape)} dtype={bank.dtype}")
        return 1
    bank_sq = (bank * bank).sum(1)
    torch.set_num_threads(8)

    rknn = RKNNLite()
    if rknn.load_rknn(MODEL) != 0:
        print(f"load_rknn failed: {MODEL}")
        return 1
    if rknn.init_runtime(core_mask=MASKS[CORE]) != 0:
        print(f"init_runtime failed: core_mask={CORE}")
        return 1

    npu_ms, rs_ms, knn_ms = [], [], []
    pre_ms = []
    for i in range(N_WARMUP + N_RUNS):
        tp = time.perf_counter()
        if RESIZE_TO:
            small = cv2.resize(frame_src.copy(), (RESIZE_TO, RESIZE_TO), interpolation=cv2.INTER_AREA)
            x = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)[None])
        t0 = time.perf_counter()
        out = rknn.inference(inputs=[x])
        t1 = time.perf_counter()
        if out is None:
            print(f"inference returned None: input shape={x.shape} dtype={x.dtype}")
            return 1
        e = out[0]
        if e.shape[0] != 1 or e.shape[1] != bank.shape[1]:
            print(f"embedding shape mismatch: {e.shape} dtype={e.dtype}, bank={tuple(bank.shape)}")
            return 1
        emb = torch.from_numpy(e).permute(0, 2, 3, 1).reshape(-1, e.shape[1]).float().contiguous()
        t2 = time.perf_counter()
        dist = knn_min_dist(emb, bank, bank_sq)
        score = float(dist.max())
        t3 = time.perf_counter()
        if i >= N_WARMUP:
            pre_ms.append((t0 - tp) * 1e3)
            npu_ms.append((t1 - t0) * 1e3)
            rs_ms.append((t2 - t1) * 1e3)
            knn_ms.append((t3 - t2) * 1e3)

    tot = np.array(pre_ms) + np.array(npu_ms) + np.array(rs_ms) + np.array(knn_ms)
    print(f"pre_ms   {stats(pre_ms)} (resize AREA + BGR2RGB, {'on' if RESIZE_TO else 'off'})")
    print(f"model={MODEL.split('/')[-1]} core={CORE} out={e.shape} {e.dtype} patches={emb.shape[0]} bank={tuple(bank.shape)}")
    print(f"npu_ms   {stats(npu_ms)}")
    print(f"reshape  {stats(rs_ms)}")
    print(f"knn_ms   {stats(knn_ms)}")
    print(f"total_ms {stats(tot)} fps_total={1000.0 / tot.mean():.2f} fps_npu_only={1000.0 / np.mean(npu_ms):.1f} last_score={score:.3f}")
    rknn.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
