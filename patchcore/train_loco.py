"""Fit PatchCore (anomalib defaults) on the normal training images of one MVTec LOCO category.

Usage: python train_loco.py <category> [coreset_ratio] [backbone]
PatchCore has no gradient training. "fit" extracts the patch features of the normal images and builds the memory bank (coreset).
Only train/good is used. Test sets for the evaluation are prepared separately by export/prep_loco.py (structural defects only).
Writes results/<category>_<backbone>_c<ratio>/Patchcore/.../weights/lightning/model.ckpt, the same place as patchcore/train.py for MVTec AD.
"""
import sys
import time
from pathlib import Path

# progress bar output goes to a file here: rich would use the legacy Windows console writer and fail on cp949
import rich.console

rich.console.detect_legacy_windows = lambda: False
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
from anomalib.data import Folder
from anomalib.data.utils import TestSplitMode, ValSplitMode
from anomalib.engine import Engine
from anomalib.models import Patchcore

LOCO_ROOT = Path(r"@@ROOT_WIN@@\datasets\mvtec_loco")
OUT_ROOT = Path(r"@@ROOT_WIN@@\results")

CATEGORY = sys.argv[1]
CORESET = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
BACKBONE = sys.argv[3] if len(sys.argv) > 3 else "wide_resnet50_2"
BATCH = 16


def main() -> int:
    train_dir = LOCO_ROOT / CATEGORY / "train" / "good"
    if not train_dir.is_dir():
        print(f"training images missing: {train_dir}")
        return 1
    if not torch.cuda.is_available():
        print(f"CUDA unavailable: torch={torch.__version__} (fit on CPU is too slow)")
        return 1
    out_dir = OUT_ROOT / f"{CATEGORY}_{BACKBONE}_c{CORESET}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dm = Folder(
        name=CATEGORY,
        root=LOCO_ROOT / CATEGORY,
        normal_dir="train/good",
        normal_test_dir="test/good",
        abnormal_dir="test/structural_anomalies",
        train_batch_size=BATCH,
        eval_batch_size=BATCH,
        num_workers=0,
        test_split_mode=TestSplitMode.FROM_DIR,
        val_split_mode=ValSplitMode.SAME_AS_TEST,   # same as the MVTec AD run; the memory bank only uses the training images
    )
    model = Patchcore(backbone=BACKBONE, layers=("layer2", "layer3"), pre_trained=True, coreset_sampling_ratio=CORESET)
    engine = Engine(default_root_dir=out_dir, accelerator="gpu", devices=1, logger=False)
    t0 = time.perf_counter()
    try:
        engine.fit(model=model, datamodule=dm)
    except torch.cuda.OutOfMemoryError as e:
        print(f"CUDA OOM during fit: batch={BATCH} backbone={BACKBONE} device=cuda dtype=float32: {e}")
        return 1
    bank = model.model.memory_bank
    print(f"RESULT category={CATEGORY} backbone={BACKBONE} coreset={CORESET} fit_s={time.perf_counter() - t0:.1f} "
          f"bank shape={tuple(bank.shape)} dtype={bank.dtype}")
    ckpts = sorted(out_dir.rglob("model.ckpt"))
    print(f"checkpoint: {ckpts[-1] if ckpts else 'NOT FOUND'}")
    return 0 if ckpts else 1


if __name__ == "__main__":
    sys.exit(main())
