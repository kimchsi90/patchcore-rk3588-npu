"""fp32 reference of the exact fused graphs (same projection seed and bank as the RKNN models).

Usage: python fp32_fused_ref.py   -> results/mvtec_fused_fp32.csv
Seed per category comes from results/head_seeds.csv (default seed 1 -> tag random768_c0.01).
"""
import csv
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

WORK = Path(r"@@ROOT_WIN@@\work")
OUT = Path(r"@@ROOT_WIN@@\results\mvtec_fused_fp32.csv")
SEEDS = Path(r"@@ROOT_WIN@@\results\head_seeds.csv")
CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
        "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def tag_for(cat: str, tags: dict) -> str:
    return tags.get(cat, "random768_c0.01")


def main() -> int:
    tags = {r["category"]: r["tag"] for r in csv.DictReader(open(SEEDS))}
    rows_out = []
    for cat in CATS:
        w = WORK / f"{cat}_256"
        model = onnx.load(str(w / f"fused_{tag_for(cat, tags)}.onnx"))
        sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]
        rows = list(csv.reader(open(w / "test_labels.csv")))[1:]
        scores, maps, masks, labels = [], [], [], []
        for name, label in rows:
            bgr = cv2.imread(str(w / "test" / f"{name}.png"), cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"cannot read {cat}/{name}")
                return 1
            im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = ((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
            out = dict(zip(names, sess.run(None, {"image": x.astype(np.float32)})))
            xp = out["xproj"][0].astype(np.float64)
            d2 = (xp ** 2).sum(0).reshape(-1) - out["m"].reshape(-1).astype(np.float64)
            h, ww = xp.shape[-2:]
            s = np.sqrt(np.clip(d2, 0, None)).reshape(h, ww)
            maps.append(gaussian_filter(np.kron(s, np.ones((256 // h, 256 // ww))), sigma=4).astype(np.float32))
            scores.append(float(s.max()))
            labels.append(int(label))
            if int(label):
                masks.append(cv2.imread(str(w / "test_masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 127)
            else:
                masks.append(np.zeros((256, 256), bool))
        i_auc = roc_auc_score(labels, scores)
        p_auc = roc_auc_score(np.stack(masks).reshape(-1), np.stack(maps).reshape(-1))
        print(f"RESULT {cat} fused_fp32 ({tag_for(cat, tags)}): image_AUROC={i_auc:.4f} pixel_AUROC={p_auc:.4f}", flush=True)
        rows_out.append((cat, tag_for(cat, tags), f"{i_auc:.4f}", f"{p_auc:.4f}"))
    with open(OUT, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["category", "tag", "image_auroc", "pixel_auroc"])
        wr.writerows(rows_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
