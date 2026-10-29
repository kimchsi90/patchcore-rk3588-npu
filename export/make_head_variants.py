"""Make timing variants of a kNN head ONNX to find the host-side overhead of chaining two RKNN models.

  <name>_monly.onnx : only output m (xproj output removed)  -> shows the cost of reading xproj back
Usage: python make_head_variants.py <head.onnx>
"""
import sys
from pathlib import Path

import onnx

src = Path(sys.argv[1])
model = onnx.load(str(src))
keep = [o for o in model.graph.output if o.name == "m"]
if len(keep) != 1:
    raise SystemExit(f"output 'm' not found in {src}")
del model.graph.output[:]
model.graph.output.extend(keep)
onnx.checker.check_model(model)
out = src.with_name(src.stem + "_monly.onnx")
onnx.save(model, str(out))
print(f"wrote {out}")
