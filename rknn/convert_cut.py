"""RKNN-Toolkit2 default conversion (fp16) of an ONNX model with chosen output tensors, for bisecting where the NPU result deviates.

Usage: python convert_cut.py <onnx> <out.rknn> <comma separated tensor names>
Same settings as convert_default.py; load_onnx(outputs=[...]) keeps only the part of the graph that the named tensors need.
"""
import os
import sys

from rknn.api import RKNN

ONNX_PATH, OUT_PATH, NAMES = sys.argv[1:4]


def main() -> int:
    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588")
    if rknn.load_onnx(model=ONNX_PATH, outputs=NAMES.split(",")) != 0:
        print(f"load_onnx failed: {ONNX_PATH} outputs={NAMES}")
        return 1
    if rknn.build(do_quantization=False) != 0:
        print("build failed")
        return 1
    if rknn.export_rknn(OUT_PATH) != 0:
        print("export_rknn failed")
        return 1
    rknn.release()
    print(f"exported: {OUT_PATH} size_MB={os.path.getsize(OUT_PATH) / 1e6:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
