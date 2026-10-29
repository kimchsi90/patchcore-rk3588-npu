"""Build the baseline memory bank (raw 1536-ch patch features, 10% k-center greedy coreset) for a category.

Usage: python make_baseline_bank.py <dataset_root> <category> [ratio] [size]
Reads <dataset_root>/<category>/train/good/*.png, writes work/<category>_<size>/memory_bank.npy (float32 [N, C]).
Uses the shared ImageNet WRN50 backbone ONNX (work/bottle_256/patchcore_npu_256.onnx for size 256).
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torchvision.transforms import v2

ROOT, CAT = Path(sys.argv[1]), sys.argv[2]
RATIO = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
SIZE = int(sys.argv[4]) if len(sys.argv) > 4 else 256
ONNX = Path(r"@@ROOT_WIN@@\work\bottle_256\patchcore_npu_256.onnx")
OUT = Path(rf"@@ROOT_WIN@@\work\{CAT}_{SIZE}\memory_bank.npy")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
resize = v2.Resize((SIZE, SIZE), antialias=True)


def k_center_greedy(x: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = x @ (torch.randn(x.shape[1], 128, generator=g).to(x.device) / np.sqrt(128))
    idx = [int(torch.randint(0, z.shape[0], (1,), generator=g))]
    mind = torch.full((z.shape[0],), float("inf"), device=z.device)
    for _ in range(n - 1):
        mind = torch.minimum(mind, ((z - z[idx[-1]]) ** 2).sum(1))
        idx.append(int(mind.argmax()))
    return torch.tensor(idx, device=x.device)


def main() -> int:
    files = sorted((ROOT / CAT / "train" / "good").glob("*.png"))
    if not files or not ONNX.is_file():
        print(f"missing input: train images={len(files)} onnx={ONNX.is_file()} root={ROOT}")
        return 1
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    feats = []
    for p in files:
        t = resize(v2.functional.pil_to_tensor(Image.open(p).convert("RGB")))
        img = np.array(v2.functional.to_pil_image(t)).astype(np.float32) / 255.0
        x = ((img - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        e = sess.run(None, {"image": x})[0][0]
        feats.append(torch.from_numpy(e).permute(1, 2, 0).reshape(-1, e.shape[0]))
    flat = torch.cat(feats).cuda()
    n_bank = int(flat.shape[0] * RATIO)
    idx = k_center_greedy(flat, n_bank)
    bank = flat[idx].cpu().numpy().astype(np.float32)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT, bank)
    print(f"{CAT}: train={len(files)} patches={flat.shape[0]} bank={bank.shape} -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
