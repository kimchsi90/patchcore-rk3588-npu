"""fp32 reference with the anomalib memory banks (same banks as quant_multi.py), all categories.

Usage: python fp32_ref_multi.py   -> prints RESULT lines and writes results/mvtec_fp32_ref.csv
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

WORK = Path(r"@@ROOT_WIN@@\work")
ONNX = WORK / "bottle_256" / "patchcore_npu_256.onnx"
OUT = Path(r"@@ROOT_WIN@@\results\mvtec_fp32_ref.csv")
CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
        "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
dev = torch.device("cuda")


def main() -> int:
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    rows_out = []
    for cat in CATS:
        w = WORK / f"{cat}_256"
        rows = list(csv.reader(open(w / "test_labels.csv")))[1:]
        bank = torch.from_numpy(np.load(w / "memory_bank.npy")).float().to(dev)
        bank_sq = (bank * bank).sum(1)
        scores, maps, masks, labels = [], [], [], []
        for name, label in rows:
            bgr = cv2.imread(str(w / "test" / f"{name}.png"), cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"cannot read {cat}/{name}")
                return 1
            im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = ((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
            e = torch.from_numpy(sess.run(None, {"image": x.astype(np.float32)})[0][0]).to(dev)
            c, h, ww = e.shape
            f = e.permute(1, 2, 0).reshape(-1, c)
            d2 = (f * f).sum(1, keepdim=True) - 2.0 * f @ bank.T + bank_sq[None, :]
            s = d2.min(1).values.clamp_min(0).sqrt().reshape(h, ww).cpu().numpy()
            maps.append(gaussian_filter(np.kron(s, np.ones((im.shape[0] // h, im.shape[1] // ww))), sigma=4).astype(np.float32))
            scores.append(float(s.max()))
            labels.append(int(label))
            if int(label):
                mk = cv2.imread(str(w / "test_masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
                masks.append(mk > 127)
            else:
                masks.append(np.zeros(im.shape[:2], bool))
        i_auc = roc_auc_score(labels, scores)
        p_auc = roc_auc_score(np.stack(masks).reshape(-1), np.stack(maps).reshape(-1))
        print(f"RESULT {cat} fp32_ref: image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f} bank={tuple(bank.shape)}", flush=True)
        rows_out.append((cat, f"{i_auc:.4f}", f"{p_auc:.4f}", bank.shape[0]))
    with open(OUT, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["category", "image_auroc", "pixel_auroc", "bank"])
        wr.writerows(rows_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
