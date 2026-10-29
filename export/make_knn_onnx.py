"""Build ONNX graphs that compute the kNN term on the NPU, as MatMul or as 1x1 Conv.

For each patch x and bank entry b:  ||x-b||^2 = ||x||^2 + (||b||^2 - 2 x.b)
The graph returns m = min_j (||b_j||^2 - 2 x.b_j) per patch. ||x||^2 is added on the CPU.
Input x: [1, D, 32, 32] (the NPU backbone output after the PCA 1x1 Conv).

Usage: python make_knn_onnx.py <out_dir> <D> <M> [bank.npy]
Writes knn_matmul_D{D}_M{M}.onnx and knn_conv_D{D}_M{M}.onnx.
Without bank.npy a random bank is used (enough for speed tests, not for accuracy).
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OUT = Path(sys.argv[1])
D, M = int(sys.argv[2]), int(sys.argv[3])
H = W = 32
N = H * W


def load_bank() -> np.ndarray:
    if len(sys.argv) > 4:
        bank = np.load(sys.argv[4]).astype(np.float32)
        if bank.shape != (M, D):
            raise ValueError(f"bank shape {bank.shape} != ({M}, {D})")
        return bank
    return np.random.default_rng(0).standard_normal((M, D)).astype(np.float32)


def build_matmul(bank: np.ndarray) -> onnx.ModelProto:
    w = numpy_helper.from_array((-2.0 * bank.T).astype(np.float32), "W")          # [D, M]
    b = numpy_helper.from_array((bank * bank).sum(1)[None, None, :].astype(np.float32), "B")  # [1,1,M]
    shape = numpy_helper.from_array(np.array([1, D, N], dtype=np.int64), "shape")
    nodes = [
        helper.make_node("Reshape", ["x", "shape"], ["r"]),
        helper.make_node("Transpose", ["r"], ["t"], perm=[0, 2, 1]),            # [1, N, D]
        helper.make_node("MatMul", ["t", "W"], ["mm"]),                          # [1, N, M]
        helper.make_node("Add", ["mm", "B"], ["d"]),
        helper.make_node("ReduceMin", ["d"], ["m"], axes=[2], keepdims=0),       # [1, N]
    ]
    g = helper.make_graph(nodes, "knn_matmul",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D, H, W])],
                          [helper.make_tensor_value_info("m", TensorProto.FLOAT, [1, N])],
                          initializer=[w, b, shape])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])


def build_conv(bank: np.ndarray) -> onnx.ModelProto:
    w = numpy_helper.from_array((-2.0 * bank)[:, :, None, None].astype(np.float32), "W")  # [M, D, 1, 1]
    b = numpy_helper.from_array((bank * bank).sum(1).astype(np.float32), "B")               # [M]
    nodes = [
        helper.make_node("Conv", ["x", "W", "B"], ["d"], kernel_shape=[1, 1]),               # [1, M, H, W]
        helper.make_node("ReduceMin", ["d"], ["m"], axes=[1], keepdims=0),                   # [1, H, W]
    ]
    g = helper.make_graph(nodes, "knn_conv",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D, H, W])],
                          [helper.make_tensor_value_info("m", TensorProto.FLOAT, [1, H, W])],
                          initializer=[w, b])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])


def build_gmax(bank: np.ndarray, chunk: int = 2140) -> onnx.ModelProto:
    """Conv -> Reshape -> Transpose -> GlobalMaxPool, so the reduction over the bank runs as pooling.

    Weights are +2b with bias -||b||^2, so the pooled value is max_j(2 x.b_j - ||b_j||^2) = -(min term).
    The bank is split in chunks (RKNN falls back to CPU for very large channel counts).
    """
    inits, nodes, outs = [], [], []
    for ci, s in enumerate(range(0, bank.shape[0], chunk)):
        part = bank[s:s + chunk]
        mc = part.shape[0]
        inits.append(numpy_helper.from_array((2.0 * part)[:, :, None, None].astype(np.float32), f"W{ci}"))
        inits.append(numpy_helper.from_array((-(part * part).sum(1)).astype(np.float32), f"B{ci}"))
        inits.append(numpy_helper.from_array(np.array([1, mc, 1, N], dtype=np.int64), f"S{ci}"))
        nodes += [
            helper.make_node("Conv", ["x", f"W{ci}", f"B{ci}"], [f"d{ci}"], kernel_shape=[1, 1]),
            helper.make_node("Reshape", [f"d{ci}", f"S{ci}"], [f"r{ci}"]),
            helper.make_node("Transpose", [f"r{ci}"], [f"t{ci}"], perm=[0, 3, 2, 1]),   # [1, N, 1, mc]
            helper.make_node("GlobalMaxPool", [f"t{ci}"], [f"g{ci}"]),                    # [1, N, 1, 1]
        ]
        outs.append(f"g{ci}")
    if len(outs) == 1:
        nodes.append(helper.make_node("Identity", outs, ["m"]))
    else:
        nodes.append(helper.make_node("Max", outs, ["m"]))
    g = helper.make_graph(nodes, "knn_gmax",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, D, H, W])],
                          [helper.make_tensor_value_info("m", TensorProto.FLOAT, [1, N, 1, 1])],
                          initializer=inits)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    bank = load_bank()
    for name, build in (("matmul", build_matmul), ("conv", build_conv), ("gmax", build_gmax)):
        model = build(bank)
        onnx.checker.check_model(model)
        path = OUT / f"knn_{name}_D{D}_M{M}.onnx"
        onnx.save(model, str(path))
        print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
