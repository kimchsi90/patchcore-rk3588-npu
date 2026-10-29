"""RKNN-Toolkit2 default conversion of an ONNX model: only target_platform is set, no mean/std, no quantization (fp16).

Usage: python convert_default.py <onnx> <out.rknn>
Used for the baseline built from anomalib's own ONNX export. That graph contains the ImageNet normalization itself and expects a
float image in [0, 1], so the board feeds float32 [0, 1] data and nothing is folded into the RKNN model.
"""
import os
import sys

from rknn.api import RKNN

ONNX_PATH, OUT_PATH = sys.argv[1:3]


def main() -> int:
    if not os.path.isfile(ONNX_PATH):
        print(f"onnx not found: {ONNX_PATH}")
        return 1
    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588")
    if rknn.load_onnx(model=ONNX_PATH) != 0:
        print(f"load_onnx failed: {ONNX_PATH}")
        return 1
    if rknn.build(do_quantization=False) != 0:
        print(f"build failed: {ONNX_PATH}")
        return 1
    if rknn.export_rknn(OUT_PATH) != 0:
        print(f"export_rknn failed: {OUT_PATH}")
        return 1
    rknn.release()
    print(f"exported: {OUT_PATH} size_MB={os.path.getsize(OUT_PATH) / 1e6:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
