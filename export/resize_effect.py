"""Effect of the resize method on the anomalib PatchCore model (fp32 ONNX, CPU) for one MVTec AD category.

Usage: python resize_effect.py <category>
Reads the original test images, resizes them with torchvision (reference), OpenCV INTER_AREA and Pillow BILINEAR to 256x256,
runs work/<cat>_256/patchcore_full_256.onnx and compares image scores, image AUROC and pixel AUROC.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision.transforms import v2

CAT = sys.argv[1]
SIZE = 256
W = Path(rf"@@ROOT_WIN@@\work\{CAT}_{SIZE}")
SRC = Path(rf"@@ROOT_WIN@@\datasets\mvtec_ad\{CAT}\test")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
tv = v2.Resize((SIZE, SIZE), antialias=True)

METHODS = {
    "torchvision": lambda rgb: tv(torch.from_numpy(rgb).permute(2, 0, 1).contiguous()).permute(1, 2, 0).contiguous().numpy(),
    "cv2 INTER_AREA": lambda rgb: cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
    "Pillow BILINEAR": lambda rgb: np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.BILINEAR)),
}


def main() -> int:
    rows = list(csv.reader(open(W / "test_labels.csv")))[1:]
    labels = np.array([int(r[1]) for r in rows])
    masks = np.stack([(cv2.imread(str(W / "test_masks" / f"{n}.png"), 0) > 127) if int(l) else np.zeros((SIZE, SIZE), bool)
                      for n, l in rows])
    sess = ort.InferenceSession(str(W / "patchcore_full_256.onnx"), providers=["CPUExecutionProvider"])
    res = {k: ([], []) for k in METHODS}
    for n, _ in rows:
        kind, stem = n.split("_", 1)[0], n.split("_", 1)[1]
        rgb = np.array(Image.open(next(SRC.rglob(f"{n.rsplit('_', 1)[0]}/{n.rsplit('_', 1)[1]}.png"))).convert("RGB"))
        for k, f in METHODS.items():
            x = ((f(rgb).astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
            s, m = sess.run(None, {"image": x})
            res[k][0].append(float(s.reshape(-1)[0]))
            res[k][1].append(m[0, 0].astype(np.float16))
    ref = np.array(res["torchvision"][0])
    print(f"{CAT}: {len(rows)} test images")
    for k, (sc, mp) in res.items():
        sc = np.array(sc)
        i_auc = roc_auc_score(labels, sc)
        p_auc = roc_auc_score(masks.reshape(-1), np.stack(mp).astype(np.float32).reshape(-1))
        rel = np.abs(sc - ref) / ref
        print(f"{k:16s} image AUROC {i_auc:.4f}  pixel AUROC {p_auc:.4f}  image score vs torchvision: mean rel diff {100 * rel.mean():.3f}%  max {100 * rel.max():.3f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
