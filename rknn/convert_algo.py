"""Convert an image-input ONNX to RKNN (rk3588) with a chosen quantization algorithm.

Usage: python convert_algo.py <onnx> <out.rknn> <int8|fp16> <calib.txt> <normal|mmse|kl_divergence>
ImageNet mean/std are applied inside the model; the board feeds raw RGB uint8.
"""
import os
import sys

from rknn.api import RKNN

ONNX_PATH, OUT_PATH, MODE, CALIB, ALGO = sys.argv[1:6]


def main() -> int:
    if not os.path.isfile(ONNX_PATH):
        print(f"onnx not found: {ONNX_PATH}")
        return 1
    quant = MODE == "int8"
    if quant and not os.path.isfile(CALIB):
        print(f"calibration list not found: {CALIB}")
        return 1
    rknn = RKNN(verbose=False)
    extra = {}
    if os.environ.get("RKNN_SINGLE_CORE") == "1":
        extra["single_core_mode"] = True
    if os.environ.get("RKNN_OPT_LEVEL"):
        extra["optimization_level"] = int(os.environ["RKNN_OPT_LEVEL"])
    if os.environ.get("RKNN_PRUNE") == "1":
        extra["model_pruning"] = True
    if os.environ.get("RKNN_REMOVE_RESHAPE") == "1":
        extra["remove_reshape"] = True
    if os.environ.get("RKNN_COMPRESS") == "1":
        extra["compress_weight"] = True
    if os.environ.get("RKNN_COMPUTE_ORDER"):
        extra["compute_order"] = os.environ["RKNN_COMPUTE_ORDER"]
    if os.environ.get("RKNN_MEM_STRATEGY"):
        extra["memory_plan_strategy"] = os.environ["RKNN_MEM_STRATEGY"]
    if os.environ.get("RKNN_QDTYPE"):
        extra["quantized_dtype"] = os.environ["RKNN_QDTYPE"]
    batch = int(os.environ["RKNN_BATCH"]) if os.environ.get("RKNN_BATCH") else None
    rknn.config(mean_values=[[123.675, 116.28, 103.53]], std_values=[[58.395, 57.12, 57.375]],
                target_platform="rk3588", quantized_algorithm=ALGO, **extra)
    if rknn.load_onnx(model=ONNX_PATH) != 0:
        print(f"load_onnx failed: {ONNX_PATH}")
        return 1
    if rknn.build(do_quantization=quant, dataset=CALIB if quant else None, rknn_batch_size=batch) != 0:
        print(f"build failed: mode={MODE} algo={ALGO} calib={CALIB}")
        return 1
    if rknn.export_rknn(OUT_PATH) != 0:
        print(f"export_rknn failed: {OUT_PATH}")
        return 1
    rknn.release()
    print(f"exported: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
