"""Insert a ReLU between the backbone's merged embedding and the projection Conv (an identity: the embedding is >= 0).

This blocks the RKNN compiler's Concat->1x1 Conv rewrite, which crashed (SIGFPE) for some head weights.
Usage: python insert_relu_guard.py <in.onnx> <out.onnx>
Checks with onnxruntime that outputs are unchanged.
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

src, dst = sys.argv[1:3]
m = onnx.load(src)
g = m.graph
conv = next(n for n in g.node if n.op_type == "Conv" and list(n.input)[1] == "Wp")
feed = conv.input[0]                     # the Concat output ('embedding')
guard = feed + "_relu_guard"
# the Concat keeps its output name; the projection Conv now reads the guarded tensor
conv.input[0] = guard
idx = list(g.node).index(conv)
g.node.insert(idx, helper.make_node("Relu", [feed], [guard], name="relu_guard"))
onnx.checker.check_model(m)
onnx.save(m, dst)

x = np.random.default_rng(0).standard_normal((1, 3, 256, 256)).astype(np.float32)
a = ort.InferenceSession(onnx.load(src).SerializeToString(), providers=["CPUExecutionProvider"])
b = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
ra, rb = a.run(None, {"image": x}), b.run(None, {"image": x})
print(f"wrote {dst}; max|diff| per output: {[float(np.abs(p - q).max()) for p, q in zip(ra, rb)]}")
