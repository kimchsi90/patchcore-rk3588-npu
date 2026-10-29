"""Resize the ORIGINAL MVTec test images with OpenCV (as the board would) to check the AUROC impact.

Usage: python prep_cv2_resize.py <category> <src_work_dir> <out_dir> <area|linear|cubic|nearest>
Copies test_labels.csv and test_masks from src_work_dir; only the test images differ.
"""
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_ad")
CATEGORY, SRC, OUT, KIND = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
SIZE = 256
INTERP = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "nearest": cv2.INTER_NEAREST}


def main() -> int:
    if KIND not in INTERP:
        print(f"unknown interpolation: {KIND}")
        return 1
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    shutil.copy(SRC / "test_labels.csv", OUT / "test_labels.csv")
    if not (OUT / "test_masks").is_dir():
        shutil.copytree(SRC / "test_masks", OUT / "test_masks")
    n = 0
    for p in sorted((ROOT / CATEGORY / "test").rglob("*.png")):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)  # gray PNGs come back as 3 identical channels
        if img is None:
            print(f"cannot read: {p}")
            return 1
        small = cv2.resize(img, (SIZE, SIZE), interpolation=INTERP[KIND])
        if not cv2.imwrite(str(OUT / "test" / f"{p.parent.name}_{p.stem}.png"), small):
            print(f"cannot write: {p.stem}")
            return 1
        n += 1
    print(f"wrote {n} images with {KIND} to {OUT / 'test'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
