"""Build speed-only ONNX models: backbone -> PCA 1x1 Conv -> kNN Conv -> GlobalMaxPool, random weights.

Latency on the NPU depends on the graph structure, not on weight values, so no training is needed.
Usage: python make_speed_models.py <out_dir>
Writes <backbone>_<size>.onnx, calib_<size>/*.png and calib_<size>.txt (WSL paths), board_<size>.png.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from anomalib.models.components.feature_extractors import TimmFeatureExtractor

OUT = Path(sys.argv[1])
BACKBONES = ["wide_resnet50_2", "resnet18"]
SIZES = [256, 224]
D, M = 192, 2140


class FullNet(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        self.ext = TimmFeatureExtractor(backbone=backbone, pre_trained=False, layers=("layer2", "layer3")).eval()
        # timm zero-inits the last BN of every residual block; the compiler would then delete those
        # branches and the speed test would measure a smaller network. Use non-zero BN parameters.
        g = torch.Generator().manual_seed(0)
        for mod in self.ext.modules():
            if isinstance(mod, nn.BatchNorm2d):
                with torch.no_grad():
                    mod.weight.copy_(0.5 + torch.rand(mod.weight.shape, generator=g))
                    mod.bias.copy_(0.1 * torch.randn(mod.bias.shape, generator=g))
        self.pool = nn.AvgPool2d(3, 1, 1)
        with torch.no_grad():
            f = self.ext(torch.zeros(1, 3, 64, 64))
        c = sum(v.shape[1] for v in f.values())
        self.pca = nn.Conv2d(c, D, 1)
        self.knn = nn.Conv2d(D, M, 1)
        self.channels = c

    def forward(self, x):
        f = self.ext(x)
        f2, f3 = self.pool(f["layer2"]), self.pool(f["layer3"])
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear")
        xp = self.pca(torch.cat((f2, f3), 1))
        d = self.knn(xp)
        n = d.shape[2] * d.shape[3]
        t = d.reshape(1, M, 1, n).permute(0, 3, 2, 1)       # [1, N, 1, M]
        return F.adaptive_max_pool2d(t, 1), xp


def to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for size in SIZES:
        d = OUT / f"calib_{size}"
        d.mkdir(exist_ok=True)
        paths = []
        for i in range(20):
            p = d / f"{i:03d}.png"
            if not cv2.imwrite(str(p), rng.integers(0, 256, (size, size, 3), dtype=np.uint8)):
                print(f"cannot write {p}")
                return 1
            paths.append(to_wsl(p))
        (OUT / f"calib_{size}.txt").write_text("\n".join(paths) + "\n")
        cv2.imwrite(str(OUT / f"board_{size}.png"), rng.integers(0, 256, (size, size, 3), dtype=np.uint8))
        for bb in BACKBONES:
            net = FullNet(bb).eval()
            x = torch.randn(1, 3, size, size)
            with torch.no_grad():
                m, xp = net(x)
            path = OUT / f"{bb}_{size}.onnx"
            torch.onnx.export(net, x, str(path), opset_version=12, input_names=["image"],
                              output_names=["m", "xproj"], do_constant_folding=True)
            print(f"wrote {path.name} channels={net.channels} m={tuple(m.shape)} xproj={tuple(xp.shape)} "
                  f"size_MB={path.stat().st_size / 1e6:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
