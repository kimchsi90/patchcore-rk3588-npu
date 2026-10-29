"""Bisect which head tensor makes the RKNN compiler crash: start from a good fused ONNX and swap in tensors of a bad one.

Usage: python bisect_weights.py <good.onnx> <bad_padded.onnx> <out_dir>
Writes variants: swap_Bp, swap_Wk0, swap_Bk0 (each = good graph with that one tensor taken from the bad graph).
Both graphs must have identical tensor shapes (use pad_fused_chunks.py first).
"""
import sys
from pathlib import Path

import onnx
from onnx import numpy_helper

good_p, bad_p, out_dir = sys.argv[1:4]
Path(out_dir).mkdir(parents=True, exist_ok=True)
bad = {i.name: numpy_helper.to_array(i) for i in onnx.load(bad_p).graph.initializer}
for tensor in ("Bp", "Wk0", "Bk0"):
    m = onnx.load(good_p)
    for i in m.graph.initializer:
        if i.name == tensor:
            if tuple(i.dims) != bad[tensor].shape:
                raise SystemExit(f"shape mismatch for {tensor}: {tuple(i.dims)} vs {bad[tensor].shape}")
            i.CopyFrom(numpy_helper.from_array(bad[tensor], tensor))
    out = Path(out_dir) / f"swap_{tensor}.onnx"
    onnx.save(m, str(out))
    print(f"wrote {out.name}")
