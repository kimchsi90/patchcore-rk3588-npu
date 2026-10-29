"""Does a label-free quantization error predict which quantization algorithm (normal or mmse) gives the higher test AUROC?

Usage: python algo_criterion.py
Per category: the INT8 models (rmax_pf graph, normal and mmse) are run on the board on held-out normal images
(board/run_algo_criterion.ps1 -> work/<cat>_224/hd_<algo>_{m,x}.npy). The fp32 graph (onnxruntime) is the reference.
Error measures use normal images only (no defect labels):
  e_img   median over images of |max patch score (int8) - max patch score (fp32)| / fp32 max
  e_patch RMSE of the patch scores / mean fp32 patch score
  rho     Spearman rank correlation of the image scores (max patch score) between int8 and fp32 (a larger value is better)
The prediction "smaller error -> higher test image AUROC" is compared with the measured AUROC of the same two models
(results/mvtec_board.csv, labels rmax-pf-normal and rmax-pf-mmse). Writes results/algo_criterion.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(r"@@ROOT_WIN@@")
CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
        "wood", "zipper", "breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NOISE = 0.005       # AUROC differences below this are within the noise of the small test sets


def patch_scores(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    sq = (x.astype(np.float64) ** 2).sum(1).reshape(len(x), -1)
    return np.sqrt(np.clip(sq - m.reshape(len(x), -1).astype(np.float64), 0, None))


def main() -> int:
    seeds = {r["category"]: r["tag"] for r in csv.DictReader(open(ROOT / "results" / "head_seeds_random384_224.csv"))}
    auroc = {}
    for r in csv.DictReader(open(ROOT / "results" / "mvtec_board.csv")):
        auroc[(r["category"], r["label"])] = (float(r["image_auroc"]), float(r["pixel_auroc"]))
    rows = []
    for cat in CATS:
        work = ROOT / "work" / f"{cat}_224"
        if not all((work / f"hd_{a}_m.npy").is_file() for a in ("normal", "mmse")):
            print(f"{cat}: missing board dumps, skipped")
            continue
        names = [r[0] for r in list(csv.reader(open(work / "heldout_labels.csv")))[1:]]
        onnx_path = work / f"fused_{seeds.get(cat, 'random384_c0.01')}_rmax_pf.onnx"
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ms, xs = [], []
        for n in names:
            im = np.array(Image.open(work / "heldout" / f"{n}.png").convert("RGB"))
            inp = ((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
            m, x = sess.run(None, {"image": inp})
            ms.append(m); xs.append(x)
        ref = patch_scores(np.concatenate(xs), np.concatenate(ms))
        out = {}
        for a in ("normal", "mmse"):
            q = patch_scores(np.load(work / f"hd_{a}_x.npy"), np.load(work / f"hd_{a}_m.npy"))
            if q.shape != ref.shape:
                print(f"{cat} {a}: shape mismatch {q.shape} vs {ref.shape}")
                return 1
            e_img = float(np.median(np.abs(q.max(1) - ref.max(1)) / ref.max(1)))
            e_patch = float(np.sqrt(((q - ref) ** 2).mean()) / ref.mean())
            rho = float(spearmanr(q.max(1), ref.max(1)).statistic)
            out[a] = (e_img, e_patch, rho)
        an, am = auroc.get((cat, "rmax-pf-normal")), auroc.get((cat, "rmax-pf-mmse"))
        rows.append([cat, len(names)] + [f"{v:.4f}" for a in ("normal", "mmse") for v in out[a]] +
                    ([f"{an[0]:.4f}", f"{am[0]:.4f}", f"{an[1]:.4f}", f"{am[1]:.4f}"] if an and am else ["", "", "", ""]))
        print(cat, "n", len(names), "e_img n/m %.4f/%.4f" % (out["normal"][0], out["mmse"][0]), "e_patch n/m %.4f/%.4f" % (out["normal"][1], out["mmse"][1]),
              "rho n/m %.3f/%.3f" % (out["normal"][2], out["mmse"][2]), "| AUROC n/m", (f"{an[0]:.4f}/{am[0]:.4f}" if an and am else "-"), flush=True)
    cols = ["category", "n_heldout", "n_e_img", "n_e_patch", "n_rho", "m_e_img", "m_e_patch", "m_rho", "auroc_normal", "auroc_mmse", "pix_normal", "pix_mmse"]
    with open(ROOT / "results" / "algo_criterion.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(cols); wr.writerows(rows)
    print("\nagreement of 'smaller error / larger rho -> higher image AUROC' (categories with |dAUROC| >= %.3f)" % NOISE)
    for name, i_n, i_m, better in (("e_img", 2, 5, "lower"), ("e_patch", 3, 6, "lower"), ("rho", 4, 7, "higher")):
        agree = total = 0
        for r in rows:
            if not r[8]:
                continue
            d = float(r[8]) - float(r[9])
            if abs(d) < NOISE:
                continue
            pred_normal = (float(r[i_n]) < float(r[i_m])) if better == "lower" else (float(r[i_n]) > float(r[i_m]))
            total += 1
            agree += int(pred_normal == (d > 0))
        print(f"  {name:8s} agree {agree}/{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
