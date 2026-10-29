"""Compare the head initializers of the fused graphs: sizes, non-finite values, ranges. Read-only.

Usage: python inspect_fused.py <tag> <cat1> [cat2 ...]
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

TAG = sys.argv[1]
OK = {"bottle", "cable", "capsule", "carpet", "screw"}   # converted successfully
for cat in sys.argv[2:]:
    m = onnx.load(str(Path(r"@@ROOT_WIN@@\work") / f"{cat}_256" / f"fused_{TAG}.onnx"))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    head = {k: v for k, v in inits.items() if k[:2] in ("Wp", "Bp", "Wk", "Bk", "Sk")}
    wk = [v for k, v in head.items() if k.startswith("Wk")]
    bk = [v for k, v in head.items() if k.startswith("Bk")]
    nonfinite = sum(int((~np.isfinite(v)).sum()) for v in head.values() if v.dtype.kind == "f")
    rows = [w.shape[0] for w in wk]
    print(f"{cat:11s} {'OK    ' if cat in OK else 'FAILED'} chunks={rows} nonfinite={nonfinite} "
          f"Wp[{inits['Wp'].min():.3f},{inits['Wp'].max():.3f}] Bp[{inits['Bp'].min():.2f},{inits['Bp'].max():.2f}] "
          f"Wk|max|={max(float(np.abs(w).max()) for w in wk):.2f} Bk[{min(float(b.min()) for b in bk):.0f},{max(float(b.max()) for b in bk):.0f}]")
