"""Pixel-level comparison of resize methods against torchvision's antialiased bilinear Resize (the anomalib default).

Usage: python resize_compare.py <size> [images_per_category]
Reference: v2.Resize((size, size), antialias=True) on the uint8 CHW tensor of the original image (as in export/prep_data.py).
Candidates: OpenCV INTER_AREA, OpenCV INTER_LINEAR (no antialiasing), Pillow BILINEAR.
Prints per method: mean and max absolute difference in gray levels (0-255), and the share of values that differ by >= 1, >= 2, >= 5 levels.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

SIZE = int(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_ad")
CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile",
        "toothbrush", "transistor", "wood", "zipper"]
ref_resize = v2.Resize((SIZE, SIZE), antialias=True)


def reference(rgb: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    return ref_resize(t).permute(1, 2, 0).contiguous().numpy()


METHODS = {
    "cv2 INTER_AREA": lambda rgb: cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
    "cv2 INTER_LINEAR": lambda rgb: cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR),
    "Pillow BILINEAR": lambda rgb: np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.BILINEAR)),
}


def main() -> int:
    diffs = {k: [] for k in METHODS}
    n_img = 0
    for cat in CATS:
        files = sorted((ROOT / cat / "test").rglob("*.png"))[:: max(1, 20)][:N]
        for p in files:
            rgb = np.array(Image.open(p).convert("RGB"))
            ref = reference(rgb).astype(np.int16)
            for k, f in METHODS.items():
                diffs[k].append(np.abs(f(rgb).astype(np.int16) - ref).reshape(-1))
            n_img += 1
    print(f"size {SIZE}, {n_img} images from {len(CATS)} categories (original resolution to {SIZE}x{SIZE})")
    for k, v in diffs.items():
        d = np.concatenate(v)
        print(f"{k:18s} mean abs {d.mean():.3f}  max {int(d.max()):3d}  >=1 level {100 * (d >= 1).mean():5.1f}%  >=2 {100 * (d >= 2).mean():5.1f}%  >=5 {100 * (d >= 5).mean():5.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
