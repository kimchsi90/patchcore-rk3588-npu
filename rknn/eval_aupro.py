"""AUPRO (area under the per-region overlap curve up to FPR 0.3) and pixel AUROC from INT8 board dumps.

Usage: python eval_aupro.py <label> <dir suffix> <out csv> [sigma ...]      e.g. python eval_aupro.py g256-d384-c0.01-mmse _256 aupro_g256_mmse.csv 2 4 6 8
Anomaly map = nearest upsample of the patch distance sqrt(sum(xproj^2) - m) by 8, Gaussian filter (reflect-101 border) as in the C pipeline.
PRO(t) = mean over all connected ground-truth regions (8-connected, all test images) of the share of the region's pixels with score >= t.
FPR(t) = share of all pixels outside the ground-truth regions (all test images) with score >= t. AUPRO = integral of PRO over FPR in [0, 0.3] divided by 0.3.
The thresholds are the quantiles of the normal pixel scores (FPR grid of 3000 steps), so the curve is exact at those points.
Categories whose dump is missing are skipped (reported on stderr).
"""
import csv
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\npu_test")
AD = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
LOCO = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
FPR_MAX, STEPS = 0.3, 3000
EIGHT = np.ones((3, 3), dtype=int)


def aupro(maps: np.ndarray, masks: np.ndarray) -> float:
    normal = maps[~masks]
    fprs = np.linspace(0.0, FPR_MAX, STEPS + 1)
    thr = np.quantile(normal, 1.0 - fprs)            # fpr 0 -> largest normal score
    regions = []
    for m, mk in zip(maps, masks):
        if not mk.any():
            continue
        lab, n = label(mk, structure=EIGHT)
        for k in range(1, n + 1):
            regions.append(np.sort(m[lab == k]))
    if not regions:
        return float("nan")
    pro = np.zeros(len(thr))
    for r in regions:
        pro += (len(r) - np.searchsorted(r, thr, side="left")) / len(r)
    pro /= len(regions)
    return float(np.trapz(pro, fprs) / FPR_MAX)


def main() -> int:
    label_name, suf, out = sys.argv[1:4]
    sigmas = [float(v) for v in sys.argv[4:]] or [4.0]
    rows = []
    for cat in AD + LOCO:
        work = ROOT / "work" / f"{cat}{suf}"
        lab = label_name
        if not (work / f"board_{lab}_m.npy").is_file() and cat in ("metal_nut", "toothbrush") and lab == "final-mmse":
            lab = "rmax-pf-mmse"
        if cat == "metal_nut" and label_name.endswith("-normal"):
            lab = label_name + "-k550"
        try:
            m, x = np.load(work / f"board_{lab}_m.npy"), np.load(work / f"board_{lab}_x.npy")
        except OSError as e:
            print(f"{cat}: cannot load dump ({e})", file=sys.stderr)
            continue
        names = list(csv.reader(open(work / "test_labels.csv")))[1:]
        if len(names) != len(m):
            print(f"{cat}: count mismatch m={m.shape} labels={len(names)}", file=sys.stderr)
            continue
        h, w = x.shape[-2:]
        size = h * 8
        s = np.sqrt(np.clip((x.astype(np.float64) ** 2).sum(1).reshape(len(names), h, w) - m.astype(np.float64).reshape(len(names), h, w), 0, None))
        up = np.stack([np.kron(a, np.ones((size // h, size // w))) for a in s]).astype(np.float32)
        masks = np.stack([cv2.imread(str(work / "test_masks" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 127 if int(l) else np.zeros((size, size), bool) for n, l in names])
        if masks.shape[1:] != up.shape[1:]:
            print(f"{cat}: mask size {masks.shape[1:]} != map size {up.shape[1:]}", file=sys.stderr)
            continue
        for sg in sigmas:
            maps = np.stack([gaussian_filter(u, sigma=sg, mode="mirror") for u in up]).astype(np.float32)
            pa = roc_auc_score(masks.reshape(-1), maps.reshape(-1))
            ap = aupro(maps, masks)
            rows.append([cat, "AD" if cat in AD else "LOCO", label_name, sg, f"{pa:.4f}", f"{ap:.4f}"])
            print(rows[-1], flush=True)
    with open(ROOT / "results" / out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["category", "group", "label", "sigma", "pixel_auroc", "aupro"])
        wr.writerows(rows)
    for sg in sigmas:
        for g in ("AD", "LOCO"):
            sel = [r for r in rows if r[1] == g and r[3] == sg]
            if sel:
                print(f"sigma {sg} {g} n={len(sel)} pixel_auroc {st.mean(float(r[4]) for r in sel):.4f} aupro {st.mean(float(r[5]) for r in sel):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
