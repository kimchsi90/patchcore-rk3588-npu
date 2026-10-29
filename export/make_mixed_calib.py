"""Build one calibration list that mixes all 15 MVTec AD categories (N images each, evenly spaced).

The backbone weights are shared by every category, so one INT8 backbone can be calibrated once on a mixed set.
Usage: python make_mixed_calib.py <out_dir> [per_category]
Needs work/<cat>_256/calib/*.png (written by export/prep_data.py). Writes <out_dir>/calib.txt with WSL paths.
"""
import sys
from pathlib import Path

WORK = Path(r"@@ROOT_WIN@@\work")
OUT = Path(sys.argv[1])
PER = int(sys.argv[2]) if len(sys.argv) > 2 else 10
CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
        "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]


def to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    for cat in CATS:
        files = sorted((WORK / f"{cat}_256" / "calib").glob("*.png"))
        if len(files) < PER:
            print(f"{cat}: only {len(files)} calibration images, expected >= {PER}")
            return 1
        step = len(files) / PER
        lines += [to_wsl(files[int(i * step)]) for i in range(PER)]
    (OUT / "calib.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} paths to {OUT / 'calib.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
