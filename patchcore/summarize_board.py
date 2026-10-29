"""Summarize all board results: accuracy per category/config, means, speed. Reads results/*.csv.

Usage: python summarize_board.py
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

R = Path(r"@@ROOT_WIN@@\results")
CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
        "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]


def load(path, key_cols):
    out = {}
    for r in csv.DictReader(open(path)):
        out[tuple(r[k] for k in key_cols)] = r
    return out


def fmt(v):
    return f"{v[0]:.4f}/{v[1]:.4f}" if v else "-"


def mean_of(d, cats):
    vals = [d[c] for c in cats if c in d]
    if not vals:
        return None
    return statistics.mean(v[0] for v in vals), statistics.mean(v[1] for v in vals), len(vals)


base = {r["category"]: (float(r["image_auroc"]), float(r["pixel_auroc"])) for r in csv.DictReader(open(R / "mvtec_baseline.csv"))}
fp32 = {r["category"]: (float(r["image_auroc"]), float(r["pixel_auroc"])) for r in csv.DictReader(open(R / "mvtec_fused_fp32.csv"))}
board = defaultdict(dict)
for r in csv.DictReader(open(R / "mvtec_board.csv")):
    board[r["label"]][r["category"]] = (float(r["image_auroc"]), float(r["pixel_auroc"]))
speed = defaultdict(dict)
for r in csv.DictReader(open(R / "mvtec_speed.csv")):
    speed[r["label"]][r["category"]] = (float(r["npu_ms"]), float(r["post_ms"]), float(r["total_ms"]), float(r["fps"]))

labels = ["int8-normal", "d384-int8-normal", "int8-mmse"]
print("image/pixel AUROC per category (board NPU unless noted)")
print(f"{'category':11s} {'baseline':>15s} {'fp32 768':>15s} {'768 normal':>15s} {'384 normal':>15s} {'768 mmse':>15s}")
for c in CATS:
    print(f"{c:11s} {fmt(base.get(c)):>15s} {fmt(fp32.get(c)):>15s} " + " ".join(f"{fmt(board[l].get(c)):>15s}" for l in labels))

print("\nmeans over the categories that each column has")
for name, d in (("baseline", base), ("fp32 same graph 768", fp32), *[(l, board[l]) for l in labels]):
    m = mean_of(d, CATS)
    print(f"{name:22s} n={m[2]:2d} image={m[0]:.4f} pixel={m[1]:.4f}")

print("\nsame-category comparison of the mmse subset against the other columns")
sub = [c for c in CATS if c in board["int8-mmse"]]
for name, d in (("baseline", base), ("fp32 same graph 768", fp32), ("768 normal", board["int8-normal"]),
                ("384 normal", board["d384-int8-normal"]), ("768 mmse", board["int8-mmse"])):
    m = mean_of(d, sub)
    print(f"{name:22s} n={m[2]:2d} image={m[0]:.4f} pixel={m[1]:.4f}")

print("\nbest INT8 per category = mmse if measured else 768 normal; mean over 15")
best = {c: board["int8-mmse"].get(c, board["int8-normal"].get(c)) for c in CATS}
m = mean_of(best, CATS)
b = mean_of(base, CATS)
print(f"mixed best: image={m[0]:.4f} pixel={m[1]:.4f}   baseline: image={b[0]:.4f} pixel={b[1]:.4f}   delta image={m[0]-b[0]:+.4f} pixel={m[1]-b[1]:+.4f}")

print("\nspeed (3 cores, pinned, no resize): category npu/post/total ms and FPS")
print(f"{'category':11s} {'768 ms':>8s} {'768 FPS':>8s} {'384 ms':>8s} {'384 FPS':>8s}")
for c in CATS:
    a, d = speed["int8-normal"].get(c), speed["d384-int8-normal"].get(c)
    print(f"{c:11s} {a[2] if a else float('nan'):8.1f} {a[3] if a else float('nan'):8.1f} {d[2] if d else float('nan'):8.1f} {d[3] if d else float('nan'):8.1f}")
for l in ("int8-normal", "d384-int8-normal"):
    f = [v[3] for v in speed[l].values()]
    print(f"{l:20s} n={len(f)} mean FPS={statistics.mean(f):.1f} min={min(f):.1f} max={max(f):.1f}")
