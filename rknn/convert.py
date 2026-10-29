"""Convert the PatchCore NPU-part ONNX to RKNN (rk3588).

Usage: python convert.py <onnx> <out.rknn> <int8|fp16> [calib.txt]
ImageNet mean/std are applied inside the RKNN model, so the board feeds raw RGB uint8.
"""
import os
import sys

from rknn.api import RKNN

ONNX_PATH, OUT_PATH, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
CALIB = sys.argv[4] if len(sys.argv) > 4 else None


def main() -> int:
    if not os.path.isfile(ONNX_PATH):
        print(f"onnx not found: {ONNX_PATH}")
        return 1
    if MODE not in ("int8", "fp16"):
        print(f"mode must be int8 or fp16: {MODE}")
        return 1
    quant = MODE == "int8"
    if quant and not (CALIB and os.path.isfile(CALIB)):
        print(f"calibration list required for int8: {CALIB}")
        return 1

    rknn = RKNN(verbose=bool(os.environ.get("RKNN_VERBOSE")))
    rknn.config(mean_values=[[123.675, 116.28, 103.53]],
                std_values=[[58.395, 57.12, 57.375]],
                target_platform="rk3588")
    ret = rknn.load_onnx(model=ONNX_PATH)
    if ret != 0:
        print(f"load_onnx failed: ret={ret} path={ONNX_PATH}")
        return 1
    ret = rknn.build(do_quantization=quant, dataset=CALIB if quant else None)
    if ret != 0:
        print(f"build failed: ret={ret} mode={MODE} calib={CALIB}")
        return 1
    ret = rknn.export_rknn(OUT_PATH)
    if ret != 0:
        print(f"export_rknn failed: ret={ret} path={OUT_PATH}")
        return 1
    rknn.release()
    print(f"exported: {OUT_PATH} mode={MODE} size_MB={os.path.getsize(OUT_PATH) / 1e6:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
