"""List initializers whose values differ between two fused ONNX files with identical shapes. Read-only."""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

a = {i.name: numpy_helper.to_array(i) for i in onnx.load(sys.argv[1]).graph.initializer}
b = {i.name: numpy_helper.to_array(i) for i in onnx.load(sys.argv[2]).graph.initializer}
print("only in first:", sorted(set(a) - set(b))[:5], "only in second:", sorted(set(b) - set(a))[:5])
diff = []
for k in sorted(set(a) & set(b)):
    if a[k].shape != b[k].shape:
        diff.append((k, "SHAPE", a[k].shape, b[k].shape))
    elif not np.array_equal(a[k], b[k]):
        diff.append((k, "VALUES", a[k].shape, float(np.abs(a[k].astype(np.float64) - b[k]).max())))
print(f"{len(diff)} tensors differ:")
for d in diff:
    print("  ", d)
