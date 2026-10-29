"""Export the complete anomalib PatchCore model (backbone, nearest-neighbor search, image score, anomaly map) to one ONNX file.

Usage: python export_full_onnx.py <category> [size] [opset]
Checkpoint: results/<category>_wide_resnet50_2_c0.1/Patchcore/MVTecAD/<category>/v*/weights/lightning/model.ckpt (10% coreset, 1536 ch).
The ONNX input is the ImageNet-normalized image (mean/std are applied by the RKNN config). Outputs: pred_score [1], anomaly_map [1,1,H,W].
Writes work/<category>_<size>/patchcore_full_<size>.onnx and checks the ONNX output against torch.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from anomalib.models import Patchcore

CAT = sys.argv[1]
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 256
OPSET = int(sys.argv[3]) if len(sys.argv) > 3 else 12
RESULTS = Path(r"@@ROOT_WIN@@\results")
WORK = Path(r"@@ROOT_WIN@@\work")


class Full(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        out = self.m(x)
        return out.pred_score, out.anomaly_map


def main() -> int:
    # MVTec AD: Patchcore/MVTecAD/<cat>/v*, LOCO (train_loco.py): Patchcore/<cat>/v*. The newest finished checkpoint is used.
    ckpts = sorted((RESULTS / f"{CAT}_wide_resnet50_2_c0.1").rglob("model.ckpt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        print(f"checkpoint not found for {CAT}")
        return 1
    lit = Patchcore.load_from_checkpoint(str(ckpts[-1]), map_location="cpu")
    net = Full(lit.model.eval()).eval()
    bank = lit.model.memory_bank
    print(f"{CAT}: checkpoint={ckpts[-1].parent.parent.parent.name} bank={tuple(bank.shape)} dtype={bank.dtype}")
    x = torch.randn(1, 3, SIZE, SIZE)
    with torch.no_grad():
        ref = net(x)
    print(f"torch outputs: pred_score={tuple(ref[0].shape)} anomaly_map={tuple(ref[1].shape)}")
    out_dir = WORK / f"{CAT}_{SIZE}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"patchcore_full_{SIZE}.onnx"
    try:
        torch.onnx.export(net, x, str(path), opset_version=OPSET, input_names=["image"],
                          output_names=["pred_score", "anomaly_map"], do_constant_folding=True, dynamo=False)
    except (RuntimeError, ValueError, TypeError, torch.onnx.errors.OnnxExporterError) as e:
        print(f"onnx export failed: opset={OPSET} input shape={tuple(x.shape)} dtype={x.dtype}: {e}")
        return 1
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    ops = sorted({n.op_type for n in model.graph.node})
    print(f"nodes={len(model.graph.node)} size_MB={path.stat().st_size / 1e6:.1f} ops={ops}")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": x.numpy()})
    d0 = float(np.abs(got[0].reshape(-1) - ref[0].numpy().reshape(-1)).max())
    d1 = float(np.abs(got[1] - ref[1].numpy()).max())
    print(f"onnx vs torch: pred_score max_abs_diff={d0:.2e} anomaly_map max_abs_diff={d1:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
