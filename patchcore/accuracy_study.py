"""fp32 accuracy study for MVTec AD and MVTec LOCO: coreset ratio, projection dimension and host-side score variants.

Usage: python accuracy_study.py <tag> <backbone.onnx> <size> <configs> <cat1> [cat2 ...]
configs: comma list of dim:ratio (dim 0 = no projection, 1536 ch), e.g. 384:0.01,384:0.05,0:0.1
Needs work/<cat>_<size>/{test,test_masks,test_labels.csv} (export/prep_data.py, export/prep_loco.py).
The coreset is k-center greedy on the unprojected patches (seed 0), nested: the 1% bank is the first 1% of the 10% bank.
The projection is a Gaussian random matrix (seed 1) like the NPU models. Environment CORESET_SEED / PROJ_SEED change the two seeds (default 0 and 1). Same procedure as mvtec_sweep2.py, so dim 384, ratio 0.01 at size 224
must reproduce results/mvtec_fp32_wrn50_224.csv.
Host-side variants that cost no NPU time are evaluated from the same patch distances:
  image score: max patch distance (the deployed one), mean of the top 3 / 5 / 10 patches
  anomaly map: Gaussian blur sigma 2 / 4 (deployed) / 6 / 8
Appends to results/accuracy_study_<tag>.csv.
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
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torchvision.transforms import v2

TAG, ONNX, SIZE, CONFIGS = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
CATS = sys.argv[5:]
LOCO = {"breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"}
ROOT_AD = Path(r"E:\npu_test\datasets\mvtec_ad")
ROOT_LOCO = Path(r"E:\npu_test\datasets\mvtec_loco")
WORKROOT = Path(r"E:\npu_test\work")
OUT = Path(rf"E:\npu_test\results\accuracy_study_{TAG}.csv")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIGMAS = (2, 4, 6, 8)
TOPK = (3, 5, 10)
dev = torch.device("cuda")
resize = v2.Resize((SIZE, SIZE), antialias=True)
cfgs = [(int(d), float(r)) for d, r in (c.split(":") for c in CONFIGS.split(","))]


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


def k_center_greedy(x: torch.Tensor, n: int, seed: int = int(os.environ.get("CORESET_SEED", "0"))) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = x @ (torch.randn(x.shape[1], 128, generator=g).to(x.device) / np.sqrt(128))
    idx = [int(torch.randint(0, z.shape[0], (1,), generator=g))]
    mind = torch.full((z.shape[0],), float("inf"), device=z.device)
    for _ in range(n - 1):
        mind = torch.minimum(mind, ((z - z[idx[-1]]) ** 2).sum(1))
        idx.append(int(mind.argmax()))
    return torch.tensor(idx, device=x.device)


def projection(d: int, c: int) -> torch.Tensor:
    if d == 0:
        return torch.eye(c, device=dev)
    g = torch.Generator(device="cpu").manual_seed(int(os.environ.get("PROJ_SEED", "1")))
    return (torch.randn(c, d, generator=g) / np.sqrt(d)).to(dev)


def evaluate(bank, test_proj, labels, masks):
    h = w = int(np.sqrt(test_proj.shape[1]))
    bank_sq = (bank * bank).sum(1)
    s_all = []
    for x in test_proj:
        d2 = (x * x).sum(1, keepdim=True) - 2.0 * x @ bank.T + bank_sq[None, :]
        s_all.append(d2.min(1).values.clamp_min(0).sqrt().reshape(h, w).cpu().numpy())
    s_all = np.stack(s_all)
    flat = np.sort(s_all.reshape(len(s_all), -1), axis=1)[:, ::-1]
    res = {"image_max": roc_auc_score(labels, flat[:, 0])}
    for k in TOPK:
        res[f"image_top{k}"] = roc_auc_score(labels, flat[:, :k].mean(1))
    up = np.stack([np.kron(s, np.ones((SIZE // h, SIZE // w))) for s in s_all]).astype(np.float32)
    for sg in SIGMAS:
        maps = np.stack([gaussian_filter(u, sigma=sg) for u in up]).astype(np.float32)
        res[f"pixel_s{sg}"] = roc_auc_score(masks.reshape(-1), maps.reshape(-1))
    return res


def main() -> int:
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.is_file()
    cols = ["category", "dim", "ratio", "bank", "image_max"] + [f"image_top{k}" for k in TOPK] + [f"pixel_s{s}" for s in SIGMAS]
    with open(OUT, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(cols)
        for cat in CATS:
            root = ROOT_LOCO if cat in LOCO else ROOT_AD
            work = WORKROOT / f"{cat}_{SIZE}"
            if not (work / "test_labels.csv").is_file():
                print(f"{cat}: {work}\\test_labels.csv missing", flush=True)
                return 1
            rows = list(csv.reader(open(work / "test_labels.csv")))[1:]
            labels = np.array([int(l) for _, l in rows])
            masks = np.stack([
                (cv2.imread(str(work / "test_masks" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 127) if int(l)
                else np.zeros((SIZE, SIZE), bool) for n, l in rows])
            t0 = time.perf_counter()
            train = embed_all(sess, [load_resized(p) for p in sorted((root / cat / "train" / "good").glob("*.png"))]).to(dev)
            test = embed_all(sess, [cv2.cvtColor(cv2.imread(str(work / "test" / f"{n}.png")), cv2.COLOR_BGR2RGB) for n, _ in rows]).to(dev)
            flat = train.reshape(-1, train.shape[-1])
            n_patches, c = flat.shape
            order = k_center_greedy(flat, int(n_patches * max(r for _, r in cfgs)))
            print(f"{cat}: train={tuple(train.shape)} test={tuple(test.shape)} prep+coreset {time.perf_counter() - t0:.0f}s", flush=True)
            for d, ratio in cfgs:
                P = projection(d, c)
                bank = flat[order[: int(n_patches * ratio)]] @ P
                res = evaluate(bank, test @ P, labels, masks)
                wr.writerow([cat, P.shape[1], ratio, bank.shape[0]] + [f"{res[k]:.4f}" for k in cols[4:]])
                f.flush()
                print(f"RESULT {cat} dim={P.shape[1]} ratio={ratio} bank={bank.shape[0]} " + " ".join(f"{k}={res[k]:.4f}" for k in cols[4:]), flush=True)
            del train, test, flat
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
