"""Check the input contract of anomalib's default ONNX export on the CPU: float image in [0, 1], batch of 2, NCHW.

Usage: python check_default_onnx.py <category>
Runs work/<cat>_256/weights/onnx/anomalib_default.onnx over the prepared test images in pairs and prints image / pixel AUROC
(anomalib's own AUROC class on the exported outputs, scores are already normalized to [0, 1] by the exported post-processing).
"""
import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import cv2
import numpy as np
import onnxruntime as ort
import torch
from anomalib.metrics.auroc import _AUROC

CAT = sys.argv[1]
W = Path(rf"@@ROOT_WIN@@\work\{CAT}_256")


def main() -> int:
    rows = list(csv.reader(open(W / "test_labels.csv")))[1:]
    labels = np.array([int(r[1]) for r in rows])
    sess = ort.InferenceSession(str(W / "weights" / "onnx" / "anomalib_default.onnx"), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    imgs = [cv2.cvtColor(cv2.imread(str(W / "test" / f"{n}.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for n, _ in rows]
    scores, maps = [], []
    for i in range(0, len(imgs), 2):
        pair = imgs[i:i + 2]
        n_real = len(pair)
        if n_real == 1:
            pair = pair * 2
        x = np.stack(pair).transpose(0, 3, 1, 2).astype(np.float32)
        outs = sess.run(None, {in_name: x})
        names = [o.name for o in sess.get_outputs()]
        o = dict(zip(names, outs))
        scores.extend(o["pred_score"][:n_real].tolist())
        maps.extend(o["anomaly_map"][:n_real, 0])
    sc = np.array(scores, np.float32)
    mp = np.stack(maps).astype(np.float32)
    masks = np.stack([(cv2.imread(str(W / "test_masks" / f"{n}.png"), 0) > 127) if int(l) else np.zeros(mp.shape[1:], bool)
                      for n, l in rows])
    img_m, pix_m = _AUROC(), _AUROC()
    img_m.update(torch.from_numpy(sc), torch.from_numpy(labels))
    pix_m.update(torch.from_numpy(mp.reshape(-1)), torch.from_numpy(masks.reshape(-1).astype(np.int64)))
    print(f"{CAT}: n={len(rows)} score range {sc.min():.3f}..{sc.max():.3f} map range {mp.min():.3f}..{mp.max():.3f} "
          f"image_AUROC={float(img_m.compute()):.4f} pixel_AUROC={float(pix_m.compute()):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
