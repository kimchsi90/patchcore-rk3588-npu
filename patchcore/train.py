"""Train PatchCore (anomalib) on one MVTec AD category and report fp32 AUROC.

Usage: python train.py <category> [coreset_ratio] [backbone]
"""
import sys
import time
from pathlib import Path

import torch
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.models import Patchcore

DATA_ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_ad")
OUT_ROOT = Path(r"@@ROOT_WIN@@\results")

CATEGORY = sys.argv[1] if len(sys.argv) > 1 else "bottle"
CORESET = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
BACKBONE = sys.argv[3] if len(sys.argv) > 3 else "wide_resnet50_2"
BATCH = 16


def main() -> int:
    cat_dir = DATA_ROOT / CATEGORY
    if not (cat_dir / "train" / "good").is_dir():
        print(f"dataset missing: {cat_dir / 'train' / 'good'}")
        return 1
    if not torch.cuda.is_available():
        print(f"CUDA unavailable: torch={torch.__version__} (training on CPU is too slow)")
        return 1

    out_dir = OUT_ROOT / f"{CATEGORY}_{BACKBONE}_c{CORESET}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dm = MVTecAD(
        root=DATA_ROOT,
        category=CATEGORY,
        train_batch_size=BATCH,
        eval_batch_size=BATCH,
        num_workers=0,
    )
    model = Patchcore(
        backbone=BACKBONE,
        layers=("layer2", "layer3"),
        pre_trained=True,
        coreset_sampling_ratio=CORESET,
    )
    engine = Engine(default_root_dir=out_dir, accelerator="gpu", devices=1, logger=False)

    t0 = time.perf_counter()
    try:
        engine.fit(model=model, datamodule=dm)
    except torch.cuda.OutOfMemoryError as e:
        print(f"CUDA OOM during fit: batch={BATCH} backbone={BACKBONE} device=cuda dtype=float32: {e}")
        return 1
    fit_s = time.perf_counter() - t0

    results = engine.test(model=model, datamodule=dm)
    bank = model.model.memory_bank
    print(f"RESULT category={CATEGORY} backbone={BACKBONE} coreset={CORESET} fit_s={fit_s:.1f}")
    print(f"RESULT memory_bank shape={tuple(bank.shape)} dtype={bank.dtype} MB={bank.numel() * bank.element_size() / 1e6:.1f}")
    for k, v in results[0].items():
        print(f"RESULT {k}={float(v):.4f}")
    ckpt = engine.trainer.checkpoint_callback.best_model_path if engine.trainer.checkpoint_callback else ""
    print(f"RESULT ckpt={ckpt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
