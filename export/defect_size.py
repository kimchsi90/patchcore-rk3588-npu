"""Defect mask area after resizing to the model input size, for MVTec AD (prepared masks) and MVTec LOCO structural defects.

Usage: python defect_size.py <size>
Area is the number of defect pixels in the size x size mask (nearest resize, mask > 127).
LOCO ground truth: ground_truth/structural_anomalies/<image id>/*.png, the union of all files is the image's defect mask.
"""
import glob
import os
import sys

import cv2
import numpy as np

SIZE = int(sys.argv[1])
AD_ROOT = r"@@ROOT_WIN@@\work"
LOCO_ROOT = r"@@ROOT_WIN@@\datasets\mvtec_loco"
AD_CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill",
           "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
LOCO_CATS = ["juice_bottle", "screw_bag", "splicing_connectors"]


def summarize(name: str, areas: list, src_hw) -> None:
    a = np.array(areas)
    print(f"{name:20s} src={src_hw} n={len(a):3d} median={np.median(a):7.0f}px p10={np.percentile(a, 10):6.0f}px "
          f"min={a.min():5.0f}px  <50px: {100.0 * (a < 50).mean():4.1f}%  <200px: {100.0 * (a < 200).mean():4.1f}%")


def main() -> int:
    rows = {}
    for c in AD_CATS:
        files = sorted(glob.glob(os.path.join(AD_ROOT, f"{c}_{SIZE}", "test_masks", "*.png")))
        areas = []
        for p in files:
            m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if m is None:
                print(f"cannot read {p}")
                return 1
            areas.append(int((m > 127).sum()))
        if not areas:
            print(f"no masks for {c} at {SIZE}")
            return 1
        rows[c] = areas
        sample = cv2.imread(os.path.join(AD_ROOT, f"{c}_{SIZE}", "test_masks", os.path.basename(files[0])), cv2.IMREAD_GRAYSCALE)
        summarize("AD " + c, areas, "x".join(map(str, sample.shape[::-1])))
    print("-" * 20)
    for c in LOCO_CATS:
        gt_root = os.path.join(LOCO_ROOT, c, "ground_truth", "structural_anomalies")
        areas = []
        src = None
        for d in sorted(glob.glob(os.path.join(gt_root, "*"))):
            union = None
            for p in glob.glob(os.path.join(d, "*.png")):
                m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if m is None:
                    print(f"cannot read {p}")
                    return 1
                src = src or m.shape[::-1]
                union = (m > 0) if union is None else (union | (m > 0))
            if union is not None:
                small = cv2.resize(union.astype(np.uint8) * 255, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
                areas.append(int((small > 127).sum()))
        if not areas:
            print(f"no structural masks for {c}: {gt_root}")
            return 1
        summarize("LOCO " + c, areas, "x".join(map(str, src)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
