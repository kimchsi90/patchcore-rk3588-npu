"""Compute ||x||^2 on the NPU: the graph returns the squared norm [1,1,H,W] instead of the 384-channel xproj.

Usage: python rewrite_norm_out.py <in.onnx> <out.onnx>
ss = Conv1x1(Mul(xproj, xproj), ones[1, D, 1, 1]) is a sum over channels built from NPU operators (a channel ReduceSum would run on the CPU).
The host then needs only d2 = ss - m instead of a sum of squares over a [D, H, W] float array, and the runtime converts 1 instead of D
output channels. Squares are quantized to int8 inside the graph, so this changes the numbers slightly (check the accuracy).
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SRC, DST = sys.argv[1:3]


def main() -> int:
    model = onnx.load(SRC)
    g = model.graph
    xproj = next((o for o in g.output if o.name == "xproj"), None)
    if xproj is None:
        print("no xproj output")
        return 1
    d, h, w = [x.dim_value for x in xproj.type.tensor_type.shape.dim][1:]
    ones = numpy_helper.from_array(np.ones((1, d, 1, 1), np.float32), "Wss")
    nodes = list(g.node) + [helper.make_node("Mul", ["xproj", "xproj"], ["xsq"]),
                            helper.make_node("Conv", ["xsq", "Wss"], ["ss"], kernel_shape=[1, 1])]
    outs = [o for o in g.output if o.name != "xproj"] + [helper.make_tensor_value_info("ss", TensorProto.FLOAT, [1, 1, h, w])]
    graph = helper.make_graph(nodes, g.name, list(g.input), outs, initializer=list(g.initializer) + [ones])
    new_model = helper.make_model(graph, opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version
    onnx.checker.check_model(new_model)
    onnx.save(new_model, DST)
    print(f"wrote {DST}: outputs {[o.name for o in outs]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
