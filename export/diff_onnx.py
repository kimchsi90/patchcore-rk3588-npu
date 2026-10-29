"""Structural diff of two ONNX files (ops, head nodes, initializer shapes, value_info, opsets). Read-only."""
import collections
import sys

import onnx

a = onnx.load(sys.argv[1])
b = onnx.load(sys.argv[2])


def summary(m, name):
    g = m.graph
    ops = collections.Counter(n.op_type for n in g.node)
    print(f"== {name}: ir={m.ir_version} opset={[(o.domain, o.version) for o in m.opset_import]} nodes={len(g.node)} "
          f"init={len(g.initializer)} value_info={len(g.value_info)} inputs={[i.name for i in g.input]} "
          f"outputs={[o.name for o in g.output]}")
    print("   ops:", dict(ops))
    return g


ga, gb = summary(a, "A (old)"), summary(b, "B (merged)")
init_a = {i.name: (tuple(i.dims), i.data_type) for i in ga.initializer}
init_b = {i.name: (tuple(i.dims), i.data_type) for i in gb.initializer}
print("initializers only in A:", sorted(set(init_a) - set(init_b))[:8])
print("initializers only in B:", sorted(set(init_b) - set(init_a))[:8])
print("initializers with different shape/type:", [(k, init_a[k], init_b[k]) for k in init_a if k in init_b and init_a[k] != init_b[k]][:8])
tail_a = [(n.op_type, list(n.input)[:2], list(n.output)) for n in ga.node[-14:]]
tail_b = [(n.op_type, list(n.input)[:2], list(n.output)) for n in gb.node[-14:]]
print("last nodes A:", tail_a)
print("last nodes B:", tail_b)
# attributes of the head convs
for name, g in (("A", ga), ("B", gb)):
    for n in g.node:
        if n.name in ("", ) and n.op_type == "Transpose":
            print(name, "Transpose attrs", [(x.name, list(x.ints)) for x in n.attribute])
            break
vi_a = {v.name for v in ga.value_info}
vi_b = {v.name for v in gb.value_info}
print("value_info only in B:", sorted(vi_b - vi_a)[:10])
