"""Export the NPU part of PatchCore (backbone + pooling + layer merge) to ONNX.

Also saves the memory bank as float32 .npy for the CPU kNN stage.
Usage: python export_onnx.py <ckpt> <out_dir> [size]
The ONNX input is the ImageNet-normalized image. Mean/std are applied by RKNN config at convert time.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from anomalib.models import Patchcore

CKPT = Path(sys.argv[1])
OUT_DIR = Path(sys.argv[2])
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 256


class NpuPart(torch.nn.Module):
    """feature_extractor -> avgpool(3,1,1) -> bilinear merge, same as PatchcoreModel.forward."""

    def __init__(self, pc_model):
        super().__init__()
        self.extractor = pc_model.feature_extractor
        self.pool = pc_model.feature_pooler
        self.layers = list(pc_model.layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(x)
        feats = {k: self.pool(v) for k, v in feats.items()}
        emb = feats[self.layers[0]]
        for name in self.layers[1:]:
            up = F.interpolate(feats[name], size=emb.shape[-2:], mode="bilinear")
            emb = torch.cat((emb, up), 1)
        return emb


def main() -> int:
    if not CKPT.is_file():
        print(f"checkpoint not found: {CKPT}")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lit = Patchcore.load_from_checkpoint(str(CKPT), map_location="cpu")
    pc = lit.model.eval()
    bank = pc.memory_bank.detach().cpu().float().numpy()
    np.save(OUT_DIR / "memory_bank.npy", bank)
    print(f"memory_bank shape={bank.shape} dtype={bank.dtype}")

    net = NpuPart(pc).eval()
    x = torch.randn(1, 3, SIZE, SIZE)
    with torch.no_grad():
        ref = net(x)
    print(f"torch out shape={tuple(ref.shape)} dtype={ref.dtype}")

    onnx_path = OUT_DIR / f"patchcore_npu_{SIZE}.onnx"
    torch.onnx.export(net, x, str(onnx_path), opset_version=12,
                      input_names=["image"], output_names=["embedding"], do_constant_folding=True)
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": x.numpy()})[0]
    if out.shape != tuple(ref.shape):
        print(f"shape mismatch: onnx={out.shape} torch={tuple(ref.shape)}")
        return 1
    max_abs = float(np.abs(out - ref.numpy()).max())
    print(f"onnx={onnx_path} max_abs_diff_vs_torch={max_abs:.2e} size_MB={onnx_path.stat().st_size / 1e6:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
