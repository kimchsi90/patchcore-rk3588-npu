"""Replace the `xproj` graph output of a fused PatchCore ONNX with s = sum over channels of xproj^2.

Usage: python add_sumsq_output.py <in.onnx> <out.onnx>
The NPU then returns m [1,n,1,1] and s [1,1,H,W]; the CPU only does d2 = s - m, sqrt and max.
s is computed as Mul(xproj, xproj) -> Conv1x1 with an all-ones kernel, so no CPU-only op (ReduceSum) is needed.
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SRC, DST = sys.argv[1:3]


def main() -> int:
    model = onnx.load(SRC)
    g = model.graph
    outs = {o.name: o for o in g.output}
    if "xproj" not in outs or "m" not in outs:
        print(f"expected outputs m and xproj, got {list(outs)}")
        return 1
    dims = [d.dim_value for d in outs["xproj"].type.tensor_type.shape.dim]
    _, c, h, w = dims
    g.initializer.append(numpy_helper.from_array(np.ones((1, c, 1, 1), np.float32), "ones_w"))
    g.initializer.append(numpy_helper.from_array(np.zeros((1,), np.float32), "ones_b"))
    g.node.append(helper.make_node("Mul", ["xproj", "xproj"], ["xsq"]))
    g.node.append(helper.make_node("Conv", ["xsq", "ones_w", "ones_b"], ["s"], kernel_shape=[1, 1]))
    del g.output[:]
    g.output.append(outs["m"])
    g.output.append(helper.make_tensor_value_info("s", TensorProto.FLOAT, [1, 1, h, w]))
    onnx.checker.check_model(model)
    onnx.save(model, DST)
    print(f"wrote {DST} outputs=m,s c={c} grid={h}x{w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
