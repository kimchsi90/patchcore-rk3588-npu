"""Build the full NPU graph: backbone -> PCA 1x1 Conv -> kNN Conv + MaxPool reduction.

Outputs of the ONNX:
  m      [1, 1024, 1, 1]   max_j (2 x.b_j - ||b_j||^2) over the bank (x = PCA-projected, centered patch)
  xproj  [1, D, 32, 32]    projected patch features, so the CPU can add ||x||^2: d^2 = ||x||^2 - m
Usage: python make_full_onnx.py <category> <work_dir> <dim> <coreset_ratio> [pca|random] [chunk]
random = Gaussian random projection (seed 1). PCA collapsed on screw (small defects live in low-variance directions).
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
from torchvision.transforms import v2

CATEGORY, WORK = sys.argv[1], Path(sys.argv[2])
DIM, RATIO = int(sys.argv[3]), float(sys.argv[4])
_extra = sys.argv[5:]
METHOD = next((a for a in _extra if a in ("pca", "random")), "pca")
CHUNK = next((int(a) for a in _extra if a.isdigit()), 2140)
ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_ad")
SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
dev = torch.device("cuda")
resize = v2.Resize((SIZE, SIZE), antialias=True)


def load_resized(path: Path) -> np.ndarray:
    t = resize(v2.functional.pil_to_tensor(Image.open(path).convert("RGB")))
    return np.array(v2.functional.to_pil_image(t))


def k_center_greedy(x: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = x @ (torch.randn(x.shape[1], 128, generator=g).to(x.device) / np.sqrt(128))
    idx = [int(torch.randint(0, z.shape[0], (1,), generator=g))]
    mind = torch.full((z.shape[0],), float("inf"), device=z.device)
    for _ in range(n - 1):
        mind = torch.minimum(mind, ((z - z[idx[-1]]) ** 2).sum(1))
        idx.append(int(mind.argmax()))
    return torch.tensor(idx, device=x.device)


def main() -> int:
    src = WORK / "patchcore_npu_256.onnx"
    if not src.is_file():
        print(f"onnx not found: {src}")
        return 1
    sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    feats = []
    for p in sorted((ROOT / CATEGORY / "train" / "good").glob("*.png")):
        x = ((load_resized(p).astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        e = sess.run(None, {"image": x.astype(np.float32)})[0][0]
        feats.append(torch.from_numpy(e).permute(1, 2, 0).reshape(-1, e.shape[0]))
    flat = torch.cat(feats).to(dev)
    n_patches, c = flat.shape
    n_bank = int(n_patches * RATIO)
    print(f"train patches={n_patches} dim={c} bank={n_bank} D={DIM}")

    mean = flat.mean(0, keepdim=True)
    if METHOD == "pca":
        sub = flat[torch.randperm(n_patches, device=dev)[:200000]] - mean
        _, vecs = torch.linalg.eigh(sub.T @ sub)
        P = vecs[:, -DIM:].flip(1).contiguous()                   # [C, D]
    else:
        g = torch.Generator(device="cpu").manual_seed(1)
        P = (torch.randn(c, DIM, generator=g) / np.sqrt(DIM)).to(dev)
    idx = k_center_greedy(flat, n_bank)
    bank = ((flat[idx] - mean) @ P).cpu().numpy().astype(np.float32)   # [M, D]
    np.save(WORK / f"bank_{METHOD}{DIM}_c{RATIO}.npy", bank)

    model = onnx.load(str(src))
    g = model.graph
    emb_name = g.output[0].name
    w_pca = numpy_helper.from_array(P.T.cpu().numpy()[:, :, None, None].astype(np.float32), "Wp")      # [D, C, 1, 1]
    b_pca = numpy_helper.from_array((-(mean @ P)[0]).cpu().numpy().astype(np.float32), "Bp")           # [D]
    g.initializer.extend([w_pca, b_pca])
    g.node.append(helper.make_node("Conv", [emb_name, "Wp", "Bp"], ["xproj"], kernel_shape=[1, 1]))

    outs = []
    N = (SIZE // 8) ** 2
    for ci, s in enumerate(range(0, bank.shape[0], CHUNK)):
        part = bank[s:s + CHUNK]
        mc = part.shape[0]
        g.initializer.extend([
            numpy_helper.from_array((2.0 * part)[:, :, None, None].astype(np.float32), f"Wk{ci}"),
            numpy_helper.from_array((-(part * part).sum(1)).astype(np.float32), f"Bk{ci}"),
            numpy_helper.from_array(np.array([1, mc, 1, N], dtype=np.int64), f"Sk{ci}"),
        ])
        g.node.extend([
            helper.make_node("Conv", ["xproj", f"Wk{ci}", f"Bk{ci}"], [f"dk{ci}"], kernel_shape=[1, 1]),
            helper.make_node("Reshape", [f"dk{ci}", f"Sk{ci}"], [f"rk{ci}"]),
            helper.make_node("Transpose", [f"rk{ci}"], [f"tk{ci}"], perm=[0, 3, 2, 1]),
            helper.make_node("GlobalMaxPool", [f"tk{ci}"], [f"gk{ci}"]),
        ])
        outs.append(f"gk{ci}")
    g.node.append(helper.make_node("Max" if len(outs) > 1 else "Identity", outs, ["m"]))

    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("m", TensorProto.FLOAT, [1, N, 1, 1]),
        helper.make_tensor_value_info("xproj", TensorProto.FLOAT, [1, DIM, SIZE // 8, SIZE // 8]),
    ])
    onnx.checker.check_model(model)
    out = WORK / f"patchcore_full_{METHOD}{DIM}_c{RATIO}.onnx"
    onnx.save(model, str(out))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) bank={bank.shape} chunks={len(outs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
