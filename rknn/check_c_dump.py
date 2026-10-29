"""Compare the C pipeline dump (board/c_api/patchcore_rt dump) with the python path (board/dump_full.py) for one category.

Usage: python check_c_dump.py <category> <dir with <cat>_m.bin, _x.bin, _score.bin> <python dump label>
Prints: number of differing values in m and x, max |C score - reference score|, image AUROC from the C scores and from the python dump.
"""
import csv
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

CAT, DUMP, LABEL = sys.argv[1:4]
W = rf"@@ROOT_WIN@@\work\{CAT}_224"


def main() -> int:
    y = np.array([int(r[1]) for r in list(csv.reader(open(rf"{W}\test_labels.csv")))[1:]])
    n = len(y)
    pm = np.load(rf"{W}\board_{LABEL}_m.npy")
    px = np.load(rf"{W}\board_{LABEL}_x.npy")
    cm = np.fromfile(rf"{DUMP}\{CAT}_m.bin", np.float32).reshape(n, -1)
    cx = np.fromfile(rf"{DUMP}\{CAT}_x.bin", np.float32).reshape(px.shape)
    cs = np.fromfile(rf"{DUMP}\{CAT}_score.bin", np.float32)
    ref = np.sqrt(np.clip((px.astype(np.float32) ** 2).sum(1).reshape(n, -1) - pm, 0, None)).max(1)
    print(f"{CAT:20s} N={n:3d}  m differs {int((pm != cm).sum()):d}/{pm.size}  x differs {int((px != cx).sum()):d}/{px.size}  "
          f"max|score C-ref| {np.abs(cs - ref).max():.1e}  AUROC C {roc_auc_score(y, cs):.4f} python {roc_auc_score(y, ref):.4f}")
    return 0 if (pm == cm).all() and (px == cx).all() else 1


if __name__ == "__main__":
    sys.exit(main())
