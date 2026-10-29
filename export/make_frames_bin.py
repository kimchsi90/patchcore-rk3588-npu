"""Pack the prepared test images of a category into one binary file for board/c_api/patchcore_rt (dump mode).

Usage: python make_frames_bin.py <category> [size=224]
Reads work/<cat>_<size>/test_labels.csv (same order as board/dump_full.py), writes work/<cat>_<size>/frames_<size>.bin
(N x size x size x 3 uint8, RGB) and prints N.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

CAT = sys.argv[1]
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 224
W = Path(rf"@@ROOT_WIN@@\work\{CAT}_{SIZE}")


def main() -> int:
    rows = list(csv.reader(open(W / "test_labels.csv")))[1:]
    out = np.empty((len(rows), SIZE, SIZE, 3), np.uint8)
    for i, r in enumerate(rows):
        bgr = cv2.imread(str(W / "test" / f"{r[0]}.png"), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (SIZE, SIZE):
            print(f"cannot read or wrong size: {r[0]}")
            return 1
        out[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out.tofile(W / f"frames_{SIZE}.bin")
    print(len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
