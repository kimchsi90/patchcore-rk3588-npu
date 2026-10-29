"""Export the NPU backbone part (layer2+layer3, 3x3 avg pool, bilinear merge) of any timm backbone with ImageNet weights.

Usage: python export_backbone.py <backbone> <size> <out.onnx>
Same graph as export_onnx.py, but built from timm weights instead of an anomalib checkpoint.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from anomalib.models.components.feature_extractors import TimmFeatureExtractor

BACKBONE, SIZE, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])


class NpuPart(nn.Module):
    def __init__(self):
        super().__init__()
        self.ext = TimmFeatureExtractor(backbone=BACKBONE, pre_trained=True, layers=("layer2", "layer3")).eval()
        self.pool = nn.AvgPool2d(3, 1, 1)

    def forward(self, x):
        f = self.ext(x)
        f2, f3 = self.pool(f["layer2"]), self.pool(f["layer3"])
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear")
        return torch.cat((f2, f3), 1)


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    net = NpuPart().eval()
    x = torch.randn(1, 3, SIZE, SIZE)
    with torch.no_grad():
        ref = net(x)
    torch.onnx.export(net, x, str(OUT), opset_version=12, input_names=["image"],
                      output_names=["embedding"], do_constant_folding=True)
    onnx.checker.check_model(onnx.load(str(OUT)))
    out = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(out - ref.numpy()).max())
    print(f"wrote {OUT.name}: backbone={BACKBONE} size={SIZE} embedding={tuple(ref.shape)} max_diff={diff:.2e} MB={OUT.stat().st_size / 1e6:.1f}")
    return 0 if diff < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
