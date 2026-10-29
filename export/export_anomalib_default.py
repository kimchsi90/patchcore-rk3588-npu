"""Export a PatchCore checkpoint with anomalib's own default ONNX export (ExportMixin.to_onnx: opset 14, dynamo exporter, dynamic axes).

Usage: python export_anomalib_default.py <category> [size]
Writes work/<category>_<size>/anomalib_default.onnx and prints the inputs, outputs, opset, ops and a comparison with the torch model.
RKNN needs static shapes, so the conversion step sets the input size; nothing else of the export is changed here.
"""
import sys
from pathlib import Path

# torch.onnx prints status symbols, the cp949 Windows console cannot encode them
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import onnx
import onnxruntime as ort
import torch
from anomalib.models import Patchcore

CAT = sys.argv[1]
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 256
RESULTS = Path(r"@@ROOT_WIN@@\results")
OUT = Path(rf"@@ROOT_WIN@@\work\{CAT}_{SIZE}")


def main() -> int:
    ckpts = sorted((RESULTS / f"{CAT}_wide_resnet50_2_c0.1").rglob("model.ckpt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        print(f"checkpoint not found for {CAT}")
        return 1
    lit = Patchcore.load_from_checkpoint(str(ckpts[-1]), map_location="cpu").eval()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        path = lit.to_onnx(export_root=OUT, model_file_name="anomalib_default", input_size=(SIZE, SIZE))
    except (RuntimeError, ValueError, TypeError, ImportError) as e:
        print(f"anomalib to_onnx failed: category={CAT} size={SIZE}: {type(e).__name__}: {e}")
        return 1
    path = Path(path)
    m = onnx.load(str(path))
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"wrote {path} size_MB={path.stat().st_size / 1e6:.1f} opset={[(o.domain, o.version) for o in m.opset_import]} ir={m.ir_version}")
    print("inputs :", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
    print("outputs:", [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
    print(f"nodes={len(m.graph.node)} ops={ops}")
    x = torch.rand(2, 3, SIZE, SIZE)   # the exported graph is fixed to a batch of 2 (torch.export specializes batch 1)
    with torch.no_grad():
        ref = lit.eval()(x)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})
    print("onnx outputs:", [(o.name, g.shape) for o, g in zip(sess.get_outputs(), got)])
    print("torch (Lightning module) outputs:", {k: tuple(v.shape) for k, v in ref._asdict().items() if v is not None})
    return 0


if __name__ == "__main__":
    sys.exit(main())
