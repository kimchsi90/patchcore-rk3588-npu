"""Replace Reshape -> Transpose -> GlobalMaxPool after each bank chunk of a fused PatchCore ONNX by one ReduceMax over channels.

Usage: python rewrite_knn_reduce.py <in.onnx> <out.onnx>
Input graph per chunk i:  xproj -> Conv(Wk_i,Bk_i) -> Reshape -> Transpose -> GlobalMaxPool(gk_i), then Max(gk_*) or Identity -> m  (m: [1,P,1,1]).
Output graph per chunk i: xproj -> Conv(Wk_i,Bk_i) -> ReduceMax(axes=[1], keepdims=1) (gk_i: [1,1,H,W]), then Max(gk_*) or Identity -> m (m: [1,1,H,W]).
The Reshape and Transpose on the 1638..2140-channel conv output are the slowest layers of the NPU graph (about 3.6 ms of 18.7 ms for bottle).
The patch order is unchanged (row-major over the H x W grid), so the CPU side only needs m.reshape(-1).
"""
import sys

import onnx
from onnx import TensorProto, helper

SRC, DST = sys.argv[1:3]


def main() -> int:
    model = onnx.load(SRC)
    g = model.graph
    chunks = sorted(int(i.name[2:]) for i in g.initializer if i.name.startswith("Wk"))
    if not chunks:
        print("no bank chunks (Wk*) found")
        return 1
    dims = [d.dim_value for d in next(o for o in g.output if o.name == "xproj").type.tensor_type.shape.dim]
    h, w = dims[2], dims[3]
    drop = set()
    for i in chunks:
        drop |= {f"rk{i}", f"tk{i}", f"gk{i}"}
    drop |= {"m"}
    keep = []
    for n in g.node:
        if set(n.output) & drop:
            continue
        keep.append(n)
    nodes = [helper.make_node("ReduceMax", [f"dk{i}"], [f"gk{i}"], axes=[1], keepdims=1) for i in chunks]
    gks = [f"gk{i}" for i in chunks]
    nodes.append(helper.make_node("Max" if len(gks) > 1 else "Identity", gks, ["m"]))
    used = {x for n in keep + nodes for x in n.input}
    inits = [i for i in g.initializer if i.name in used or not i.name.startswith("Sk")]
    inits = [i for i in inits if not i.name.startswith("Sk")]
    m_info = helper.make_tensor_value_info("m", TensorProto.FLOAT, [1, 1, h, w])
    outs = [m_info] + [o for o in g.output if o.name != "m"]
    new_graph = helper.make_graph(keep + nodes, g.name, list(g.input), outs, initializer=inits)
    new_model = helper.make_model(new_graph, opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version   # keep the input's IR version, the newest one is rejected by older runtimes
    onnx.checker.check_model(new_model)
    onnx.save(new_model, DST)
    print(f"wrote {DST} chunks={len(chunks)} grid={h}x{w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
