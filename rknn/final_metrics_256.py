"""Image-level metrics of the input 256 configuration (INT8 mmse, top-10 mean score) against the baseline, with bootstrap intervals and holdout thresholds.

Usage: python final_metrics_256.py
Per category the test images are resampled 1000 times (stratified bootstrap). The AUROC difference (256 configuration minus baseline) is averaged over the
categories of each group per resample; the 2.5 and 97.5 percentiles are the 95% interval. Holdout threshold: the normal images are split in half 200 times,
the threshold is the maximum (p100) or the 95th percentile (p95) of the calibration half, TP / FP / F1 are measured on the other half and all defect images.
Reads work/<cat>_256/board_g256-d384-c0.01-mmse_{m,x}.npy and board_anomalib-default-fp16_scores.csv (grid: -reconv1).
"""
import csv
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\npu_test")
AD = "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()
LOCO = "breakfast_box juice_bottle pushpins screw_bag splicing_connectors".split()
K, NB = 10, 1000


def holdout(normal, defect, q, rng, splits=200):
    out = []
    for _ in range(splits):
        idx = rng.permutation(len(normal))
        half = len(normal) // 2
        thr = np.percentile(normal[idx[:half]], q)
        held = normal[idx[half:]]
        tp, fp = (defect >= thr).mean(), (held >= thr).mean()
        n_tp, n_fp = (defect >= thr).sum(), (held >= thr).sum()
        out.append((tp, fp, 2 * n_tp / (2 * n_tp + n_fp + (len(defect) - n_tp))))
    return np.mean(out, axis=0)


def main() -> int:
    rng = np.random.RandomState(0)
    data = {}
    for cat in AD + LOCO:
        w = ROOT / "work" / f"{cat}_256"
        m, x = np.load(w / "board_g256-d384-c0.01-mmse_m.npy"), np.load(w / "board_g256-d384-c0.01-mmse_x.npy")
        rows = list(csv.reader(open(w / "test_labels.csv")))[1:]
        y = np.array([int(r[1]) for r in rows])
        s = np.sqrt(np.clip((x.astype(np.float64) ** 2).sum(1).reshape(len(y), -1) - m.astype(np.float64), 0, None))
        ours = np.sort(s, axis=1)[:, ::-1][:, :K].mean(1)
        lab = "anomalib-default-fp16-reconv1" if cat == "grid" else "anomalib-default-fp16"
        brow = list(csv.reader(open(w / f"board_{lab}_scores.csv")))[1:]
        base = np.array([float(r[2]) for r in brow])
        if [r[0] for r in brow] != [r[0] for r in rows]:
            print(f"{cat}: image order differs")
            return 1
        data[cat] = (y, ours, base)
    diffs = {g: [] for g in ("AD", "LOCO")}
    for _ in range(NB):
        per = {"AD": [], "LOCO": []}
        for cat, (y, o, b) in data.items():
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            per["AD" if cat in AD else "LOCO"].append(roc_auc_score(y[ix], o[ix]) - roc_auc_score(y[ix], b[ix]))
        for g in per:
            diffs[g].append(np.mean(per[g]))
    for g in ("AD", "LOCO"):
        d = np.array(diffs[g])
        pt = np.mean([roc_auc_score(y, o) - roc_auc_score(y, b) for c, (y, o, b) in data.items() if (c in AD) == (g == "AD")])
        print(f"{g}: image AUROC difference (256 configuration top-10 minus baseline) {pt:+.4f}, 95% interval [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")
    for q, name in ((100.0, "p100"), (95.0, "p95")):
        for tag, idx in (("ours", 1), ("baseline", 2)):
            res = {g: [] for g in ("AD", "LOCO")}
            for cat, v in data.items():
                y = v[0]
                sc = v[idx]
                res["AD" if cat in AD else "LOCO"].append(holdout(sc[y == 0], sc[y == 1], q, rng))
            for g in res:
                tp, fp, f1 = np.mean(res[g], axis=0)
                print(f"{name} {tag:8s} {g:4s} TP {tp:.3f} FP {fp:.3f} F1 {f1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
