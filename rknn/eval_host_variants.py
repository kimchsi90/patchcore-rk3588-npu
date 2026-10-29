"""Host-side score variants on the INT8 board dumps of the final models (no NPU cost): image score max / top-k mean, anomaly map sigma.

Usage: python eval_host_variants.py   (reads work/<cat>_224/board_final-mmse_{m,x}.npy, or board_rmax-pf-mmse for categories whose best head is plain pf)
Writes results/host_variants_int8.csv and prints the group means.
"""
import csv
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

ROOT = Path(r"@@ROOT_WIN@@")
AD = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
LOCO = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
TOPK, SIGMAS = (1, 3, 5, 10), (2, 4, 6, 8)
MODES = ("reflect", "mirror")   # scipy default (edge repeated) and reflect-101, which the C pipeline and anomalib use


def main() -> int:
    rows_out = []
    for cat in AD + LOCO:
        work = ROOT / "work" / f"{cat}_224"
        pre = work / "board_final-mmse"
        if not Path(str(pre) + "_m.npy").is_file():
            pre = work / "board_rmax-pf-mmse"
        if not Path(str(pre) + "_m.npy").is_file():
            print(f"{cat}: no INT8 dump", file=sys.stderr)
            return 1
        m, x = np.load(str(pre) + "_m.npy"), np.load(str(pre) + "_x.npy")
        rows = list(csv.reader(open(work / "test_labels.csv")))[1:]
        if m.shape[0] != len(rows) or x.shape[0] != len(rows):
            print(f"{cat}: count mismatch m={m.shape} x={x.shape} labels={len(rows)}", file=sys.stderr)
            return 1
        h, w = x.shape[-2:]
        size = h * 8
        s_all, labels, masks = [], [], []
        for i, (name, lab) in enumerate(rows):
            sq = (x[i].astype(np.float64) ** 2).sum(0).reshape(-1)
            s_all.append(np.sqrt(np.clip(sq - m[i].astype(np.float64), 0, None)).reshape(h, w))
            labels.append(int(lab))
            masks.append(cv2.imread(str(work / "test_masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 127 if int(lab) else np.zeros((size, size), bool))
        s_all, labels = np.stack(s_all), np.array(labels)
        flat = np.sort(s_all.reshape(len(s_all), -1), axis=1)[:, ::-1]
        res = {f"image_top{k}": roc_auc_score(labels, flat[:, :k].mean(1)) for k in TOPK}
        up = np.stack([np.kron(s, np.ones((size // h, size // w))) for s in s_all]).astype(np.float32)
        mk = np.stack(masks).reshape(-1)
        for md in MODES:
            for sg in SIGMAS:
                res[f"pixel_{md}_s{sg}"] = roc_auc_score(mk, np.stack([gaussian_filter(u, sigma=sg, mode=md) for u in up]).astype(np.float32).reshape(-1))
        rows_out.append([cat, "AD" if cat in AD else "LOCO", Path(str(pre)).name] + [f"{v:.4f}" for v in res.values()])
        print(cat, " ".join(f"{k}={v:.4f}" for k, v in res.items()), flush=True)
    cols = ["category", "group", "source"] + [f"image_top{k}" for k in TOPK] + [f"pixel_{md}_s{s}" for md in MODES for s in SIGMAS]
    with open(ROOT / "results" / "host_variants_int8.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        wr.writerows(rows_out)
    for g in ("AD", "LOCO"):
        sel = [r for r in rows_out if r[1] == g]
        print(g, len(sel), " ".join(f"{c}={st.mean(float(r[i]) for r in sel):.4f}" for i, c in enumerate(cols) if i >= 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
