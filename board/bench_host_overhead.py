"""Where does the head time go? Time one head with float32 NCHW input, output variants and pass-through input.

Usage: python3 bench_host_overhead.py <head.rknn> [head_monly.rknn]
Random input (timing only). Run with frequencies pinned.
"""
import sys
import time

import numpy as np
from rknnlite.api import RKNNLite

HEAD = sys.argv[1]
HEAD_M = sys.argv[2] if len(sys.argv) > 2 else None
N = 40


def load(path):
    r = RKNNLite()
    if r.load_rknn(path) != 0 or r.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
        raise RuntimeError(f"cannot init NPU model: {path}")
    return r


def timeit(label, fn):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(N):
        a = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - a) * 1e3)
    print(f"{label:58s} mean={np.mean(ts):6.2f} p50={np.percentile(ts, 50):6.2f} ms", flush=True)


def main() -> int:
    rng = np.random.default_rng(0)
    emb = np.ascontiguousarray(np.abs(rng.standard_normal((1, 1536, 32, 32))).astype(np.float32))
    hd = load(HEAD)
    timeit("head float32 NCHW input, outputs m + xproj", lambda: hd.inference(inputs=[emb], data_format="nchw"))
    emb8 = rng.integers(-100, 100, size=(1, 1536, 32, 32), dtype=np.int8)
    try:
        timeit("head int8 input (inputs_pass_through), outputs m + xproj",
               lambda: hd.inference(inputs=[emb8], data_format="nchw", inputs_pass_through=[1]))
    except Exception as e:  # report API differences instead of hiding them
        print(f"pass-through not usable: {type(e).__name__}: {str(e)[:120]}")
    if HEAD_M:
        hm = load(HEAD_M)
        timeit("head_monly float32 NCHW input, output m only", lambda: hm.inference(inputs=[emb], data_format="nchw"))
        try:
            timeit("head_monly int8 input (pass-through), output m only",
                   lambda: hm.inference(inputs=[emb8], data_format="nchw", inputs_pass_through=[1]))
        except Exception as e:
            print(f"pass-through not usable: {type(e).__name__}: {str(e)[:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
