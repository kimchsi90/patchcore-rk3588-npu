"""fp32 sweep for other backbones / input sizes: memory-bank reductions on all given MVTec AD categories.

Usage: python mvtec_sweep2.py <tag> <backbone.onnx> <size> <configs> <cat1> [cat2 ...]
configs: comma list of method:dim:ratio, method in base|random (base ignores dim), e.g. base:0:0.01,random:192:0.01
Needs work/<cat>_<size>/{test,test_masks,test_labels.csv} from export/prep_data.py <cat> <dir> <size>.
Appends to results/mvtec_fp32_<tag>.csv (category,method,dim,ratio,bank,gmac,image_auroc,pixel_auroc).
"""
import csv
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

TAG, ONNX, SIZE, CONFIGS = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
CATS = sys.argv[5:]
ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_ad")
WORKROOT = Path(r"@@ROOT_WIN@@\work")
OUT = Path(rf"@@ROOT_WIN@@\results\mvtec_fp32_{TAG}.csv")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
dev = torch.device("cuda")
resize = v2.Resize((SIZE, SIZE), antialias=True)
cfgs = [(m, int(d), float(r)) for m, d, r in (c.split(":") for c in CONFIGS.split(","))]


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


def projection(method: str, d: int, c: int) -> torch.Tensor:
    if method == "base":
        return torch.eye(c, device=dev)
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


def main() -> int:
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.is_file()
    with open(OUT, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["category", "method", "dim", "ratio", "bank", "gmac", "image_auroc", "pixel_auroc"])
        for cat in CATS:
            work = WORKROOT / f"{cat}_{SIZE}"
            if not (work / "test_labels.csv").is_file():
                print(f"{cat}: {work}\\test_labels.csv missing (run export/prep_data.py)", flush=True)
                return 1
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
            order = k_center_greedy(flat, int(n_patches * max(r for _, _, r in cfgs)))
            print(f"{cat}: train={tuple(train.shape)} test={tuple(test.shape)} prep+coreset {time.perf_counter() - t0:.0f}s", flush=True)
            for method, d, ratio in cfgs:
                P = projection(method, d, c)
                bank = flat[order[: int(n_patches * ratio)]] @ P
                i_auc, p_auc = evaluate(bank, test @ P, labels, masks)
                gmac = test.shape[1] * bank.shape[0] * bank.shape[1] / 1e9
                wr.writerow([cat, method, P.shape[1], ratio, bank.shape[0], f"{gmac:.2f}", f"{i_auc:.4f}", f"{p_auc:.4f}"])
                f.flush()
                print(f"RESULT {cat},{method},{P.shape[1]},{ratio},{bank.shape[0]},{i_auc:.4f},{p_auc:.4f}", flush=True)
            del train, test, flat
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
