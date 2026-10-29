"""Replace the CPU ReduceMax over the kNN conv output by an element-wise Max tree on the NPU plus a small ReduceMax.

Usage: python rewrite_max_tree.py <in.onnx> <out.onnx> [max_final_channels] [split|conv]
RK3588 runs ReduceMax on the CPU (not in the NPU operator list) but element-wise Max, Split and Conv on the NPU.
Per bank chunk i:   dk_i [1,C,H,W] -> ReduceMax(axes=[1]) -> gk_i
becomes:            dk_i [1,C',H,W] (conv rows padded to C' = ceil(C/2^L)*2^L by repeating the last row, which never changes a max)
                    -> L x ( Split(axis=1, two equal halves) -> Max ) -> [1,C'/2^L,H,W] -> ReduceMax(axes=[1]) -> gk_i
L is the smallest value for which the remaining channel count is <= max_final_channels (default 24), so the CPU only reduces
a few channels. The result is bit-identical in fp32 (a maximum of the same values), only the quantized graph can differ.
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

SRC, DST = sys.argv[1:3]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 24
MODE = sys.argv[4] if len(sys.argv) > 4 else "split"   # split: Split+Max per level; conv: 2^L separate convs + a Max tree (no Split)


def main() -> int:
    model = onnx.load(SRC)
    g = model.graph
    init = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    reduces = [n for n in g.node if n.op_type == "ReduceMax"]
    if not reduces:
        print("no ReduceMax found")
        return 1
    new_nodes, replace, drop_init, new_init = [], {}, set(), []
    for r in reduces:
        conv = prod.get(r.input[0])
        if conv is None or conv.op_type != "Conv" or len(conv.input) < 3:
            print(f"unexpected producer of {r.input[0]}")
            return 1
        w = numpy_helper.to_array(init[conv.input[1]])       # [C, D, 1, 1]
        b = numpy_helper.to_array(init[conv.input[2]])       # [C]
        c = w.shape[0]
        lv = 0
        while -(-c // (1 << lv)) > K:
            lv += 1
        c2 = -(-c // (1 << lv)) * (1 << lv)
        if c2 > c:
            pad = c2 - c
            w = np.concatenate([w, np.repeat(w[-1:], pad, axis=0)], axis=0)
            b = np.concatenate([b, np.repeat(b[-1:], pad, axis=0)], axis=0)
        drop_init |= {conv.input[1], conv.input[2]}
        tag = r.output[0]
        attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
        if MODE == "conv":
            # 2^lv separate convolutions (consecutive row blocks) and a pairwise Max tree: no Split operator
            n_blk, blk = 1 << lv, c2 // (1 << lv)
            nodes, outs = [], []
            for j in range(n_blk):
                wn, bn, on = f"{conv.input[1]}_p{j}", f"{conv.input[2]}_p{j}", f"{tag}_c{j}"
                new_init += [numpy_helper.from_array(w[j * blk:(j + 1) * blk].astype(np.float32), wn),
                             numpy_helper.from_array(b[j * blk:(j + 1) * blk].astype(np.float32), bn)]
                nodes.append(helper.make_node("Conv", [conv.input[0], wn, bn], [on], **attrs))
                outs.append(on)
            lvl = 0
            while len(outs) > 1:
                nxt = []
                for j in range(0, len(outs), 2):
                    o_ = f"{tag}_m{lvl}_{j // 2}"
                    nodes.append(helper.make_node("Max", [outs[j], outs[j + 1]], [o_]))
                    nxt.append(o_)
                outs, lvl = nxt, lvl + 1
            cur, ch = outs[0], blk
        else:
            wn, bn = conv.input[1] + "_t", conv.input[2] + "_t"
            new_init += [numpy_helper.from_array(w.astype(np.float32), wn), numpy_helper.from_array(b.astype(np.float32), bn)]
            nodes = [helper.make_node("Conv", [conv.input[0], wn, bn], list(conv.output), name=conv.name, **attrs)]
            cur, ch = conv.output[0], c2
            for k in range(lv):
                half = ch // 2
                a_, b_, o_ = f"{tag}_a{k}", f"{tag}_b{k}", f"{tag}_x{k + 1}"
                nodes.append(helper.make_node("Split", [cur], [a_, b_], axis=1, split=[half, half]))
                nodes.append(helper.make_node("Max", [a_, b_], [o_]))
                cur, ch = o_, half
        nodes.append(helper.make_node("ReduceMax", [cur], list(r.output), axes=[1], keepdims=1))
        replace[conv.output[0]] = nodes   # keyed by output name: protobuf node wrappers are recreated on each iteration, id() is unsafe
        replace[r.output[0]] = []
        print(f"{r.input[0]}: {c} ch -> pad {c2}, {lv} levels, final {ch} ch")
    out_nodes = []
    for n in g.node:
        if n.output and n.output[0] in replace:
            out_nodes.extend(replace[n.output[0]])
        else:
            out_nodes.append(n)
    inits = [i for i in g.initializer if i.name not in drop_init] + new_init
    graph = helper.make_graph(out_nodes, g.name, list(g.input), list(g.output), initializer=inits)
    new_model = helper.make_model(graph, opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version
    onnx.checker.check_model(new_model)
    onnx.save(new_model, DST)
    print(f"wrote {DST}: nodes {len(g.node)} -> {len(out_nodes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
