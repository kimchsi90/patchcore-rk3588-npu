"""Pad every kNN chunk of a fused ONNX to a fixed size by repeating bank rows (the max over the bank is unchanged).

Used to test whether the RKNN compiler crash depends on the chunk size.
Usage: python pad_fused_chunks.py <in.onnx> <out.onnx> [chunk=2140]
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

src, dst = sys.argv[1], sys.argv[2]
CHUNK = int(sys.argv[3]) if len(sys.argv) > 3 else 2140
m = onnx.load(src)
inits = {i.name: i for i in m.graph.initializer}
n_pad = 0
for name in [n for n in inits if n.startswith("Wk")]:
    idx = name[2:]
    w = numpy_helper.to_array(inits[name])            # [M, D, 1, 1]
    b = numpy_helper.to_array(inits["Bk" + idx])      # [M]
    s = numpy_helper.to_array(inits["Sk" + idx])      # [1, M, 1, N]
    rows = w.shape[0]
    if rows == CHUNK:
        continue
    take = np.arange(CHUNK) % rows                    # repeat existing rows cyclically
    new_w, new_b = w[take], b[take]
    new_s = s.copy()
    new_s[1] = CHUNK
    for key, val in ((name, new_w), ("Bk" + idx, new_b), ("Sk" + idx, new_s)):
        inits[key].CopyFrom(numpy_helper.from_array(val, key))
    n_pad += 1
    print(f"padded {name}: {rows} -> {CHUNK}")
onnx.checker.check_model(m)
onnx.save(m, dst)
print(f"wrote {dst} ({n_pad} chunks padded)")
