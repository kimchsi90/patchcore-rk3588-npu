"""Swap pairs of head tensors from a bad fused ONNX into a good one (see bisect_weights.py).

Usage: python bisect_pairs.py <good.onnx> <bad_padded.onnx> <out_dir>
"""
import itertools
import sys
from pathlib import Path

import onnx
from onnx import numpy_helper

good_p, bad_p, out_dir = sys.argv[1:4]
bad = {i.name: numpy_helper.to_array(i) for i in onnx.load(bad_p).graph.initializer}
for pair in itertools.combinations(("Bp", "Wk0", "Bk0"), 2):
    m = onnx.load(good_p)
    for i in m.graph.initializer:
        if i.name in pair:
            i.CopyFrom(numpy_helper.from_array(bad[i.name], i.name))
    out = Path(out_dir) / ("pair_" + "_".join(pair) + ".onnx")
    onnx.save(m, str(out))
    print(f"wrote {out.name}")
