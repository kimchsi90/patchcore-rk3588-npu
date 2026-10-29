"""fp32 sweep over MVTec AD categories: baseline vs smaller banks / random projections.

The backbone is the same pretrained WRN50 for every category, so one ONNX is shared; only the
memory bank is built per category (k-center greedy on the training patches).
Usage: python mvtec_fp32_sweep.py <cat1> [cat2 ...]
Appends rows to @@ROOT_WIN@@\results\mvtec_fp32.csv
"""
import csv
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torchvision.transforms import v2

ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_ad")
WORKROOT = Path(r"@@ROOT_WIN@@\work")
ONNX = WORKROOT / "bottle_256" / "patchcore_npu_256.onnx"
OUT = Path(r"@@ROOT_WIN@@\results\mvtec_fp32_all.csv")
PY = r"@@PC_PYTHON@@"
SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# PCA is kept in the sweep: it collapsed on screw but may win on other categories.
CONFIGS = [("base", 1536, 0.1), ("base", 1536, 0.01),
           ("random", 768, 0.01), ("random", 384, 0.01), ("random", 384, 0.1),
           ("random", 192, 0.01), ("random", 192, 0.1),
           ("pca", 768, 0.01), ("pca", 384, 0.01), ("pca", 384, 0.1),
           ("pca", 192, 0.01), ("pca", 192, 0.1), ("pca", 96, 0.1)]
dev = torch.device("cuda")
resize = v2.Resize((SIZE, SIZE), antialias=True)


def load_resized(path: Path) -> np.ndarray:
    t = resize(v2.functional.pil_to_tensor(Image.open(path).convert("RGB")))
    return np.array(v2.functional.to_pil_image(t))


def embed_all(sess, imgs) -> torch.Tensor:
    out = []
    for im in imgs:
        x = ((im.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        e = sess.run(None, {"image": x.astype(np.float32)})[0][0]
        out.append(torch.from_numpy(e).permute(1, 2, 0).reshape(-1, e.shape[0]))
    return torch.stack(out)


def k_center_greedy(x: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = x @ (torch.randn(x.shape[1], 128, generator=g).to(x.device) / np.sqrt(128))
    idx = [int(torch.randint(0, z.shape[0], (1,), generator=g))]
    mind = torch.full((z.shape[0],), float("inf"), device=z.device)
    for _ in range(n - 1):
        mind = torch.minimum(mind, ((z - z[idx[-1]]) ** 2).sum(1))
        idx.append(int(mind.argmax()))
    return torch.tensor(idx, device=x.device)


def projection(method: str, d: int, flat: torch.Tensor) -> torch.Tensor:
    c = flat.shape[1]
    if method == "base":
        return torch.eye(c, device=dev)
    if method == "pca":
        sub = flat[torch.randperm(flat.shape[0], device=dev)[:200000]]
        sub = sub - sub.mean(0, keepdim=True)
        _, vecs = torch.linalg.eigh(sub.T @ sub)
        return vecs[:, -d:].flip(1).contiguous()
    g = torch.Generator(device="cpu").manual_seed(1)
    return (torch.randn(c, d, generator=g) / np.sqrt(d)).to(dev)


def evaluate(bank, test_proj, labels, masks):
    h = w = int(np.sqrt(test_proj.shape[1]))
    bank_sq = (bank * bank).sum(1)
    scores, maps = [], []
    for x in test_proj:
        d2 = (x * x).sum(1, keepdim=True) - 2.0 * x @ bank.T + bank_sq[None, :]
        s = d2.min(1).values.clamp_min(0).sqrt().reshape(h, w).cpu().numpy()
        maps.append(gaussian_filter(np.kron(s, np.ones((SIZE // h, SIZE // w))), sigma=4).astype(np.float32))
        scores.append(float(s.max()))
    return roc_auc_score(labels, scores), roc_auc_score(masks.reshape(-1), np.stack(maps).reshape(-1))


def run_category(sess, cat: str, writer) -> None:
    work = WORKROOT / f"{cat}_256"
    if not (ROOT / cat / "train" / "good").is_dir():
        print(f"{cat}: dataset missing, skipped", flush=True)
        return
    if not (work / "test_labels.csv").is_file():
        r = subprocess.run([PY, r"@@ROOT_WIN@@\export\prep_data.py", cat, str(work), str(SIZE), "100"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"{cat}: prep_data failed: {r.stdout[-200:]} {r.stderr[-200:]}", flush=True)
            return
    rows = list(csv.reader(open(work / "test_labels.csv")))[1:]
    labels = np.array([int(l) for _, l in rows])
    masks = np.stack([
        (cv2.imread(str(work / "test_masks" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 127) if int(l)
        else np.zeros((SIZE, SIZE), bool) for n, l in rows])
    t0 = time.perf_counter()
    train = embed_all(sess, [load_resized(p) for p in sorted((ROOT / cat / "train" / "good").glob("*.png"))]).to(dev)
    test = embed_all(sess, [cv2.cvtColor(cv2.imread(str(work / "test" / f"{n}.png")), cv2.COLOR_BGR2RGB)
                            for n, _ in rows]).to(dev)
    flat = train.reshape(-1, train.shape[-1])
    n_patches, c = flat.shape
    order = k_center_greedy(flat, int(n_patches * 0.1))
    print(f"{cat}: train={tuple(train.shape)} test={tuple(test.shape)} defects={int(labels.sum())} "
          f"prep+coreset {time.perf_counter() - t0:.0f}s", flush=True)
    proj_cache = {}
    for method, d, ratio in CONFIGS:
        if (method, d) not in proj_cache:
            proj_cache[(method, d)] = projection(method, d, flat)
        P = proj_cache[(method, d)]
        bank = flat[order[: int(n_patches * ratio)]] @ P
        i_auc, p_auc = evaluate(bank, test @ P, labels, masks)
        gmac = test.shape[1] * bank.shape[0] * bank.shape[1] / 1e9
        writer.writerow([cat, method, P.shape[1], ratio, bank.shape[0], f"{gmac:.2f}", f"{i_auc:.4f}", f"{p_auc:.4f}"])
        print(f"RESULT {cat},{method},{P.shape[1]},{ratio},{bank.shape[0]},{gmac:.2f},{i_auc:.4f},{p_auc:.4f}", flush=True)
    del train, test, flat
    torch.cuda.empty_cache()


def main() -> int:
    if not ONNX.is_file():
        print(f"onnx not found: {ONNX}")
        return 1
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.is_file()
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["category", "method", "dim", "ratio", "bank", "gmac", "image_auroc", "pixel_auroc"])
        for cat in sys.argv[1:]:
            run_category(sess, cat, w)
            f.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
