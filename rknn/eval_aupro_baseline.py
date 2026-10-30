"""AUPRO and pixel AUROC of the baseline (anomalib default export, RKNN fp16) from the board anomaly maps.

Usage: python eval_aupro_baseline.py <out csv>
Reads work/<cat>_256/board_anomalib-default-fp16_map.npy (grid: the re-conversion board_anomalib-default-fp16-reconv1_map.npy, see the report) and test_masks.
"""
import csv
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from eval_aupro import AD, LOCO, ROOT, aupro  # noqa: E402


def main() -> int:
    rows = []
    for cat in AD + LOCO:
        work = ROOT / "work" / f"{cat}_256"
        lab = "anomalib-default-fp16-reconv1" if cat == "grid" else "anomalib-default-fp16"
        try:
            maps = np.load(work / f"board_{lab}_map.npy").astype(np.float32)
        except OSError as e:
            print(f"{cat}: cannot load map ({e})", file=sys.stderr)
            continue
        names = list(csv.reader(open(work / "test_labels.csv")))[1:]
        if len(names) != len(maps):
            print(f"{cat}: count mismatch maps={maps.shape} labels={len(names)}", file=sys.stderr)
            continue
        size = maps.shape[1]
        masks = np.stack([cv2.imread(str(work / "test_masks" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 127 if int(l) else np.zeros((size, size), bool) for n, l in names])
        if masks.shape[1:] != maps.shape[1:]:
            print(f"{cat}: mask size {masks.shape[1:]} != map size {maps.shape[1:]}", file=sys.stderr)
            continue
        pa, ap = roc_auc_score(masks.reshape(-1), maps.reshape(-1)), aupro(maps, masks)
        rows.append([cat, "AD" if cat in AD else "LOCO", lab, 0, f"{pa:.4f}", f"{ap:.4f}"])
        print(rows[-1], flush=True)
    with open(ROOT / "results" / sys.argv[1], "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["category", "group", "label", "sigma", "pixel_auroc", "aupro"])
        wr.writerows(rows)
    for g in ("AD", "LOCO"):
        sel = [r for r in rows if r[1] == g]
        print(f"{g} n={len(sel)} pixel_auroc {st.mean(float(r[4]) for r in sel):.4f} aupro {st.mean(float(r[5]) for r in sel):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
