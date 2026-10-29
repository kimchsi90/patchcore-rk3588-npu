"""Held-out normal images for the quantization criterion: train/good images that are not calibration images, resized like the test images.

Usage: python prep_heldout.py <cat1> [cat2 ...]   (writes work/<cat>_224/heldout/*.png and heldout_labels.csv, at most 60 images)
The calibration images (work/<cat>_224/calib/NNN.png) are named by their index in the sorted train/good list. A category with fewer than 30
unused train images (toothbrush: 60 train images, all in the calibration set) falls back to its normal test images (test/good_*.png).
"""
import csv
import shutil
import sys
from pathlib import Path

from PIL import Image
from torchvision.transforms import v2

ROOT = Path(r"@@ROOT_WIN@@")
LOCO = {"breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"}
resize = v2.Resize((224, 224), antialias=True)
MAXN = 60


def main() -> int:
    for cat in sys.argv[1:]:
        work = ROOT / "work" / f"{cat}_224"
        root = ROOT / "datasets" / ("mvtec_loco" if cat in LOCO else "mvtec_ad")
        train = sorted((root / cat / "train" / "good").glob("*.png"))
        used = {int(p.stem) for p in (work / "calib").glob("*.png")}
        free = [i for i in range(len(train)) if i not in used]
        out = work / "heldout"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir()
        names = []
        if len(free) >= 30:
            step = max(1, len(free) // MAXN)
            for i in free[::step][:MAXN]:
                im = resize(Image.open(train[i]).convert("RGB"))
                name = f"train_{i:03d}"
                im.save(out / f"{name}.png")
                names.append(name)
            src = "train"
        else:
            good = sorted((work / "test").glob("good_*.png"))
            for p in good[:MAXN]:
                shutil.copy(p, out / p.name)
                names.append(p.stem)
            src = "test_good"
        with open(work / "heldout_labels.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["name", "label"])
            wr.writerows([n, 0] for n in names)
        print(f"{cat}: {len(names)} held-out images from {src} (train {len(train)}, calibration {len(used)})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
