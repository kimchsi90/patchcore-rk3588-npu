"""Merge the shared backbone ONNX and a per-category kNN head ONNX into one graph (image -> m, xproj).

Usage: python make_fused.py <head_tag> <cat1> [cat2 ...]
Writes work/<cat>_256/fused_<head_tag>.onnx. Checks the merged graph against both parts with onnxruntime.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import compose

import os

TAG = sys.argv[1]
CATS = sys.argv[2:]
WORK = Path(r"@@ROOT_WIN@@\work")
# variants are selected with environment variables; defaults keep the 256 WRN50 behavior
SIZE = int(os.environ.get("NPU_SIZE", "256"))
DIRSUF = os.environ.get("NPU_DIR_SUFFIX", "_256")
BACKBONE = Path(os.environ.get("NPU_BACKBONE_ONNX", str(WORK / "bottle_256" / "patchcore_npu_256.onnx")))


def main() -> int:
    bb = onnx.load(str(BACKBONE))
    for cat in CATS:
        head_path = WORK / f"{cat}{DIRSUF}" / f"knn_head_{TAG}.onnx"
        if not head_path.is_file():
            print(f"{cat}: head not found: {head_path}")
            continue
        head = onnx.load(str(head_path))
        for imp in head.opset_import:  # the head only uses ops that exist unchanged in opset 12
            if imp.domain == "":
                imp.version = bb.opset_import[0].version
        head.ir_version = bb.ir_version
        merged = compose.merge_models(bb, head, io_map=[(bb.graph.output[0].name, head.graph.input[0].name)])
        merged.ir_version = bb.ir_version   # the head file carries a newer IR version than this onnxruntime reads
        # merge_models keeps both opset entries and adds value_info; the RKNN compiler crashed (SIGFPE) on that.
        # Keep a single default-domain opset and drop value_info so the graph matches the hand-built one.
        del merged.opset_import[:]
        merged.opset_import.extend([onnx.helper.make_opsetid("", bb.opset_import[0].version)])
        del merged.graph.value_info[:]
        onnx.checker.check_model(merged)
        out = WORK / f"{cat}{DIRSUF}" / f"fused_{TAG}.onnx"
        onnx.save(merged, str(out))

        x = np.random.default_rng(0).standard_normal((1, 3, SIZE, SIZE)).astype(np.float32)
        s_bb = ort.InferenceSession(str(BACKBONE), providers=["CPUExecutionProvider"])
        s_hd = ort.InferenceSession(head.SerializeToString(), providers=["CPUExecutionProvider"])
        s_fu = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        emb = s_bb.run(None, {"image": x})[0]
        ref = dict(zip([o.name for o in s_hd.get_outputs()], s_hd.run(None, {"emb": emb})))
        got = dict(zip([o.name for o in s_fu.get_outputs()], s_fu.run(None, {"image": x})))
        d_m = float(np.abs(ref["m"] - got["m"]).max())
        d_x = float(np.abs(ref["xproj"] - got["xproj"]).max())
        print(f"{cat}: wrote {out.name} size_MB={out.stat().st_size / 1e6:.1f} max_diff m={d_m:.2e} xproj={d_x:.2e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
