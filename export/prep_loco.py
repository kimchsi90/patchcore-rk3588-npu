"""Prepare MVTec LOCO AD (structural defects only) like prep_data.py does for MVTec AD.

Usage: python prep_loco.py <category> <out_dir> [size] [n_calib]
Test set = good + structural_anomalies. Logical anomalies are left out (PatchCore compares local patches and cannot see them).
Images are resized to size x size (LOCO images are not square, the aspect ratio is not kept).
Writes the same files as prep_data.py: calib/, calib.txt, test/, test_labels.csv, test_masks/.
Ground truth: ground_truth/structural_anomalies/<image id>/*.png, the union of the files is the defect mask.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_loco")
CATEGORY = sys.argv[1]
OUT = Path(sys.argv[2])
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 256
N_CALIB = int(sys.argv[4]) if len(sys.argv) > 4 else 100

resize = v2.Resize((SIZE, SIZE), antialias=True)


def load_resized(path: Path) -> Image.Image:
    t = v2.functional.pil_to_tensor(Image.open(path).convert("RGB"))
    return v2.functional.to_pil_image(resize(t))


def to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def main() -> int:
    cat = ROOT / CATEGORY
    train = sorted((cat / "train" / "good").glob("*.png"))
    if not train:
        print(f"no train images: {cat / 'train' / 'good'}")
        return 1
    for d in ("calib", "test", "test_masks"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    step = max(1, len(train) // N_CALIB)
    picked = train[::step][:N_CALIB]
    lines = []
    for p in picked:
        dst = OUT / "calib" / p.name
        load_resized(p).save(dst)
        lines.append(to_wsl(dst))
    (OUT / "calib.txt").write_text("\n".join(lines) + "\n")

    rows = []
    for kind in ("good", "structural_anomalies"):
        for p in sorted((cat / "test" / kind).glob("*.png")):
            name = f"{kind}_{p.stem}"
            load_resized(p).save(OUT / "test" / f"{name}.png")
            label = 0 if kind == "good" else 1
            rows.append((name, label))
            if label == 0:
                continue
            files = sorted((cat / "ground_truth" / kind / p.stem).glob("*.png"))
            if not files:
                print(f"mask missing: {cat / 'ground_truth' / kind / p.stem}")
                return 1
            union = None
            for f in files:
                m = np.array(Image.open(f).convert("L")) > 0
                union = m if union is None else (union | m)
            small = Image.fromarray((union.astype(np.uint8) * 255)).resize((SIZE, SIZE), Image.NEAREST)
            small.save(OUT / "test_masks" / f"{name}.png")
    with open(OUT / "test_labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([("name", "label")] + rows)
    n_def = sum(r[1] for r in rows)
    print(f"{CATEGORY}: calib={len(picked)} test={len(rows)} good={len(rows) - n_def} structural={n_def} size={SIZE} out={OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
