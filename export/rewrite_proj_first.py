"""Move the 1x1 random projection in front of the layer3 upsample (mathematically identical, cheaper on the NPU).

Usage: python rewrite_proj_first.py <in.onnx> <out.onnx>
Before:  embedding = Concat(pool(layer2), Resize(pool(layer3)))   [1536 ch at 28x28]   xproj = Conv1x1(embedding, Wp, Bp)
After :  xproj = Conv1x1(pool(layer2), Wp[:, :C2], Bp) + Resize(Conv1x1(pool(layer3), Wp[:, C2:]))   [384 ch]
Pooling, bilinear resize and a 1x1 convolution are all linear, so they commute. The upsample then works on 384 instead of 1024
channels, the layer3 projection runs on 14x14 instead of 28x28 positions, and the 1536-channel Concat disappears.
The input graph is a fused model (backbone, projection, kNN) with the tensors named '/pool/AveragePool_output_0' (layer2, pooled),
'/pool_1/AveragePool_output_0' (layer3, pooled), '/Resize_output_0', 'embedding' and 'xproj'. Unused nodes are removed.
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

SRC, DST = sys.argv[1:3]
P2, P3, UP, EMB, XP = "/pool/AveragePool_output_0", "/pool_1/AveragePool_output_0", "/Resize_output_0", "embedding", "xproj"


def main() -> int:
    model = onnx.load(SRC)
    g = model.graph
    init = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    for t in (P2, P3, UP, EMB, XP):
        if t not in prod:
            print(f"tensor not found in the graph: {t}")
            return 1
    resize, concat, conv = prod[UP], prod[EMB], prod[XP]
    if resize.op_type != "Resize" or concat.op_type != "Concat" or conv.op_type != "Conv" or list(conv.input[:1]) != [EMB]:
        print(f"unexpected structure: {resize.op_type} {concat.op_type} {conv.op_type} {list(conv.input)}")
        return 1
    if list(concat.input) != [P2, UP]:
        print(f"unexpected concat order: {list(concat.input)}")
        return 1
    w = numpy_helper.to_array(init[conv.input[1]])           # [D, C2 + C3, 1, 1]
    d, c_all = w.shape[0], w.shape[1]
    c2 = next(d_ for d_ in [512] if d_ < c_all)             # layer2 channels of WRN50 (layer3 has the rest)
    c3 = c_all - c2
    h3 = h2 = None
    shape = {v.name: [x.dim_value for x in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.output)}
    out_hw = shape.get(XP, [1, d, 0, 0])[2:]
    if out_hw[0] == 0:
        print("output grid of xproj unknown")
        return 1
    new_init = [numpy_helper.from_array(w[:, :c2].copy(), "Wp2"), numpy_helper.from_array(w[:, c2:].copy(), "Wp3"),
                numpy_helper.from_array(np.array([1, d, out_hw[0], out_hw[1]], np.int64), "Sz_up")]
    bias = list(conv.input[2:3])
    nodes = [helper.make_node("Conv", [P2, "Wp2"] + bias, ["proj2"], kernel_shape=[1, 1]),
             helper.make_node("Conv", [P3, "Wp3"], ["proj3"], kernel_shape=[1, 1]),
             helper.make_node("Resize", ["proj3", resize.input[1], resize.input[2], "Sz_up"], ["proj3_up"],
                              **{a.name: helper.get_attribute_value(a) for a in resize.attribute}),
             helper.make_node("Add", ["proj2", "proj3_up"], [XP])]
    all_nodes = []   # the new nodes take the place of the old Conv so the graph stays topologically sorted
    for n in g.node:
        if n is conv:
            all_nodes.extend(nodes)
        elif n is not resize and n is not concat:
            all_nodes.append(n)
    # dead-node removal: keep only nodes the graph outputs depend on
    need, stack = set(), [o.name for o in g.output]
    producers = {o: n for n in all_nodes for o in n.output}
    while stack:
        t = stack.pop()
        if t in need or t not in producers:
            continue
        need.add(t)
        stack.extend(producers[t].input)
    live = [n for n in all_nodes if any(o in need for o in n.output)]
    used = {x for n in live for x in n.input}
    inits = [i for i in list(g.initializer) + new_init if i.name in used]
    graph = helper.make_graph(live, g.name, list(g.input), list(g.output), initializer=inits)
    new_model = helper.make_model(graph, opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version
    onnx.checker.check_model(new_model)
    onnx.save(new_model, DST)
    print(f"wrote {DST}: nodes {len(g.node)} -> {len(live)}, projection {c_all} -> {d} ch split as {c2} + {c3}, grid {out_hw}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
