"""Resize MVTec images to the model input size once, so the board and the PC see identical pixels.

Usage: python prep_data.py <category> <out_dir> [size] [n_calib]
Writes:
  <out_dir>/calib/*.png                 normal train images (RGB uint8), for INT8 calibration
  <out_dir>/calib.txt                   one path per line (WSL path)
  <out_dir>/test/<name>.png             all test images (RGB uint8)
  <out_dir>/test_labels.csv             name,label(0 good / 1 defect)
  <out_dir>/test_masks/<name>.png       ground-truth masks resized with nearest (0/255)
"""
import csv
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_ad")
CATEGORY = sys.argv[1]
OUT = Path(sys.argv[2])
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 256
N_CALIB = int(sys.argv[4]) if len(sys.argv) > 4 else 100

resize = v2.Resize((SIZE, SIZE), antialias=True)


def load_resized(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")  # gray images become 3 identical channels
    t = v2.functional.pil_to_tensor(img)
    t = resize(t)
    return v2.functional.to_pil_image(t)


def to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def main() -> int:
    cat = ROOT / CATEGORY
    train = sorted((cat / "train" / "good").glob("*.png"))
    if not train:
        print(f"no train images: {cat / 'train' / 'good'}")
        return 1
    (OUT / "calib").mkdir(parents=True, exist_ok=True)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "test_masks").mkdir(parents=True, exist_ok=True)

    step = max(1, len(train) // N_CALIB)
    picked = train[::step][:N_CALIB]
    lines = []
    for p in picked:
        dst = OUT / "calib" / p.name
        load_resized(p).save(dst)
        lines.append(to_wsl(dst))
    (OUT / "calib.txt").write_text("\n".join(lines) + "\n")

    rows = []
    for p in sorted((cat / "test").rglob("*.png")):
        kind = p.parent.name
        name = f"{kind}_{p.stem}"
        load_resized(p).save(OUT / "test" / f"{name}.png")
        label = 0 if kind == "good" else 1
        rows.append((name, label))
        mask_path = cat / "ground_truth" / kind / f"{p.stem}_mask.png"
        if label == 1 and mask_path.is_file():
            m = Image.open(mask_path).convert("L")
            m = m.resize((SIZE, SIZE), Image.NEAREST)
            m.save(OUT / "test_masks" / f"{name}.png")
        elif label == 1:
            print(f"mask missing: {mask_path}")
            return 1
    with open(OUT / "test_labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([("name", "label")] + rows)
    print(f"calib={len(picked)} test={len(rows)} defects={sum(r[1] for r in rows)} size={SIZE} out={OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
