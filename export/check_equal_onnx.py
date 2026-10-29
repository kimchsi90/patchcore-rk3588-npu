"""Compare the outputs of two fused ONNX models on random inputs (fp32).

Usage: python check_equal_onnx.py <a.onnx> <b.onnx> [size]
"""
import sys

import numpy as np
import onnxruntime as ort

A, B = sys.argv[1:3]
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 224
a = ort.InferenceSession(A, providers=["CPUExecutionProvider"])
b = ort.InferenceSession(B, providers=["CPUExecutionProvider"])
name = a.get_inputs()[0].name
rng = np.random.RandomState(1)
for k in range(2):
    x = (rng.rand(1, 3, SIZE, SIZE).astype(np.float32) - 0.5) * 4
    oa = {o.name: r for o, r in zip(a.get_outputs(), a.run(None, {name: x}))}
    ob = {o.name: r for o, r in zip(b.get_outputs(), b.run(None, {name: x}))}
    for key in oa:
        d = float(np.abs(oa[key] - ob[key]).max())
        print(f"input {k} {key}: max abs diff {d:.3e} relative {d / (float(np.abs(oa[key]).max()) + 1e-12):.3e} shape {oa[key].shape} vs {ob[key].shape}")
