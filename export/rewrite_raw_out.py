"""Cut the channel reduction out of the RKNN graph: the graph returns the kNN conv outputs and xproj, the host does the max.

Usage: python rewrite_raw_out.py <in.onnx> <out.onnx>
Input : ... xproj -> Conv(Wk_i) = dk_i -> ReduceMax(axes=[1]) = gk_i, then Max(gk_*) or Identity -> m;  outputs [m, xproj]
Output: the same graph without ReduceMax / Max / Identity;  outputs [t_0 .. t_n, xproj]   (t_i: the tensor that fed ReduceMax i,
        [1, C_i, H, W]; the kNN conv output, or the end of a Max tree when rewrite_max_tree.py ran before)
RK3588 runs ReduceMax on the CPU inside the runtime and reads the channel axis with a large stride. The host reduces the
outer axis of a contiguous array instead, and the maximum of the same values is unchanged: m = max_i max_c dk_i.
"""
import sys

import onnx
from onnx import helper

SRC, DST = sys.argv[1:3]


def main() -> int:
    model = onnx.load(SRC)
    g = model.graph
    reduces = [n for n in g.node if n.op_type == "ReduceMax"]
    if not reduces:
        print("no ReduceMax found")
        return 1
    # a reduction that sits behind a Max tree (rewrite_max_tree.py) is cut at its own input, so the tree stays on the NPU
    tails = [r.input[0] for r in reduces]
    gk = {o for r in reduces for o in r.output}
    # drop the ReduceMax nodes and the final Max / Identity that merges their results (inputs are ReduceMax outputs only);
    # Max nodes inside a tree take other tensors and stay
    drop = {i for i, n in enumerate(g.node)   # positions, not id(): protobuf node wrappers are recreated on each iteration
            if n.op_type == "ReduceMax" or (n.op_type in ("Max", "Identity") and n.input and set(n.input) <= gk)}
    keep = [n for i, n in enumerate(g.node) if i not in drop]
    xproj = next(o for o in g.output if o.name == "xproj")
    shape_of = {v.name: v for v in onnx.shape_inference.infer_shapes(model).graph.value_info}   # tree tails have no declared shape
    outs = [shape_of[t] for t in tails] + [xproj]
    graph = helper.make_graph(keep, g.name, list(g.input), outs, initializer=list(g.initializer))
    new_model = helper.make_model(graph, opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version
    onnx.checker.check_model(new_model)
    onnx.save(new_model, DST)
    print(f"wrote {DST}: outputs {[o.name for o in outs]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
