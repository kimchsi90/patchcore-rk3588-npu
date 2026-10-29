"""PC-only study: how much do feature-dimension reduction and a smaller coreset cost in AUROC?

Reductions are linear maps, so each can be appended to the NPU graph as one 1x1 Conv.
Usage: python explore_reduction.py <category> <work_dir>
Uses the fp32 ONNX embeddings (no quantization) to isolate the effect of the reduction itself.
"""
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torchvision.transforms import v2

CATEGORY, WORK = sys.argv[1], Path(sys.argv[2])
ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_ad")
SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RATIOS = [0.1, 0.01]
DIMS = [768, 384, 192, 96]
dev = torch.device("cuda")
resize = v2.Resize((SIZE, SIZE), antialias=True)


def load_resized(path: Path) -> np.ndarray:
    t = resize(v2.functional.pil_to_tensor(Image.open(path).convert("RGB")))
    return np.array(v2.functional.to_pil_image(t))


def embed_all(sess, imgs) -> torch.Tensor:
    out = []
    for im in imgs:
        x = ((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        e = sess.run(None, {"image": x.astype(np.float32)})[0][0]  # [C,H,W]
        out.append(torch.from_numpy(e).permute(1, 2, 0).reshape(-1, e.shape[0]))
    return torch.stack(out)  # [N, P, C]


def k_center_greedy(x: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(x.shape[1], 128, generator=g).to(x.device) / np.sqrt(128)
    z = x @ proj
    idx = [int(torch.randint(0, z.shape[0], (1,), generator=g))]
    mind = torch.full((z.shape[0],), float("inf"), device=z.device)
    for _ in range(n - 1):
        d = ((z - z[idx[-1]]) ** 2).sum(1)
        mind = torch.minimum(mind, d)
        idx.append(int(mind.argmax()))
    return torch.tensor(idx, device=x.device)


def make_proj(method: str, d: int, train_flat: torch.Tensor) -> torch.Tensor:
    c = train_flat.shape[1]
    if method == "base":
        return torch.eye(c, device=dev)
    if method == "random":
        g = torch.Generator(device="cpu").manual_seed(1)
        return (torch.randn(c, d, generator=g) / np.sqrt(d)).to(dev)
    if method == "pca":
        sub = train_flat[torch.randperm(train_flat.shape[0], device=dev)[:200000]]
        sub = sub - sub.mean(0, keepdim=True)
        _, vecs = torch.linalg.eigh(sub.T @ sub)
        return vecs[:, -d:].flip(1).contiguous()
    if method == "chavg":  # PatchCore paper style: adaptive average pooling over channels
        eye = torch.eye(c, device=dev)[:, None, :]
        return F.adaptive_avg_pool1d(eye, d)[:, 0, :].contiguous()
    raise ValueError(method)


def evaluate(bank, test_proj, labels, masks):
    h = w = int(np.sqrt(test_proj.shape[1]))
    bank_sq = (bank * bank).sum(1)
    img_scores, maps = [], []
    for x in test_proj:
        d2 = (x * x).sum(1, keepdim=True) - 2.0 * x @ bank.T + bank_sq[None, :]
        s = d2.min(1).values.clamp_min(0).sqrt().reshape(h, w).cpu().numpy()
        maps.append(gaussian_filter(np.kron(s, np.ones((SIZE // h, SIZE // w))), sigma=4).astype(np.float32))
        img_scores.append(float(s.max()))
    return roc_auc_score(labels, img_scores), roc_auc_score(masks.reshape(-1), np.stack(maps).reshape(-1))


def main() -> int:
    onnx_path = WORK / "patchcore_npu_256.onnx"
    if not onnx_path.is_file():
        print(f"onnx not found: {onnx_path}")
        return 1
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    train_imgs = [load_resized(p) for p in sorted((ROOT / CATEGORY / "train" / "good").glob("*.png"))]
    rows = list(csv.reader(open(WORK / "test_labels.csv")))[1:]
    test_imgs = [cv2.cvtColor(cv2.imread(str(WORK / "test" / f"{n}.png")), cv2.COLOR_BGR2RGB) for n, _ in rows]
    labels = np.array([int(l) for _, l in rows])
    masks = np.stack([
        (cv2.imread(str(WORK / "test_masks" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 127) if int(l)
        else np.zeros((SIZE, SIZE), bool) for n, l in rows])
    t0 = time.perf_counter()
    train = embed_all(sess, train_imgs).to(dev)
    test = embed_all(sess, test_imgs).to(dev)
    print(f"embedded train={tuple(train.shape)} test={tuple(test.shape)} in {time.perf_counter() - t0:.0f}s")

    flat = train.reshape(-1, train.shape[-1])
    n_patches = flat.shape[0]
    n_max = int(n_patches * max(RATIOS))
    t0 = time.perf_counter()
    order = k_center_greedy(flat, n_max)  # greedy order is nested: 1% is the first 1% of the 10% picks
    print(f"coreset order for {n_max} of {n_patches} patches in {time.perf_counter() - t0:.0f}s")

    configs = [("base", 1536)] + [(m, d) for m in ("pca", "random", "chavg") for d in DIMS]
    print("RESULT method,dim,coreset,bank_size,knn_GMAC_per_image,image_AUROC,pixel_AUROC")
    for method, d in configs:
        P = make_proj(method, d, flat)
        test_proj = test @ P
        for r in RATIOS:
            idx = order[: int(n_patches * r)]
            bank = flat[idx] @ P
            i_auc, p_auc = evaluate(bank, test_proj, labels, masks)
            gmac = test.shape[1] * bank.shape[0] * bank.shape[1] / 1e9
            print(f"RESULT {method},{P.shape[1]},{r},{bank.shape[0]},{gmac:.2f},{i_auc:.4f},{p_auc:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
