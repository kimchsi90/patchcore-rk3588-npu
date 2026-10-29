"""Download MVTec AD through anomalib's datamodule (official source, CC BY-NC-SA 4.0)."""
import sys
from pathlib import Path

from anomalib.data import MVTecAD

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else r"@@ROOT_WIN@@\datasets\mvtec_ad")
CATEGORY = sys.argv[2] if len(sys.argv) > 2 else "bottle"


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    dm = MVTecAD(root=ROOT, category=CATEGORY)
    dm.prepare_data()
    cat_dir = ROOT / CATEGORY
    if not cat_dir.is_dir():
        print(f"category dir missing after download: {cat_dir}")
        return 1
    n_train = len(list((cat_dir / "train" / "good").glob("*.png")))
    n_test = len(list((cat_dir / "test").rglob("*.png")))
    print(f"ok: {cat_dir} train/good={n_train} test={n_test}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
