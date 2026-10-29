"""Merge the board results into results/summary_final.csv and print the markdown tables used in RESULTS_KR.md.

Usage: python make_summary.py
Reads results/mvtec_board.csv (accuracy), mvtec_stream.csv (stream FPS), mvtec_speed.csv (baseline FPS), mvtec_threshold.csv (best-threshold metrics).
Configurations: baseline (fp16, kNN on CPU), the 224 / 384 ch model before and after the ReduceMax change, INT8 normal and mmse.
"""
import csv
import statistics as st
from collections import defaultdict

R = r"@@ROOT_WIN@@\results"
AD = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
      "transistor", "wood", "zipper"]
LOCO = ["juice_bottle", "screw_bag", "splicing_connectors"]
# name -> (accuracy label, fps source, fps label, threshold label)
CONFIGS = {
    "baseline_fp16": ("base-fp16", "speed", "base-fp16-resize", "base-fp16"),
    "wrn224_384_normal": ("wrn50-224-r384-normal", "stream", "wrn50-224-r384-normal", "wrn50-224-r384-normal"),
    "wrn224_384_mmse": ("wrn50-224-r384-mmse", "stream", "wrn50-224-r384-mmse", "wrn50-224-r384-mmse"),
    "wrn224_384_rmax_normal": ("rmax-normal", "stream", "rmax-normal", "rmax-normal"),
    "wrn224_384_rmax_mmse": ("rmax-mmse", "stream", "rmax-mmse", "rmax-mmse"),
}


def read(name):
    with open(rf"{R}\{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def index(rows, key_cols, val):
    d = {}
    for r in rows:
        d[tuple(r[k] for k in key_cols)] = r[val]
    return d


board, stream, speed, thr = read("mvtec_board"), read("mvtec_stream"), read("mvtec_speed"), read("mvtec_threshold")
img = index(board, ("category", "label"), "image_auroc")
pix = index(board, ("category", "label"), "pixel_auroc")
fps_stream = index(stream, ("category", "label"), "fps")
fps_speed = index(speed, ("category", "label"), "fps")
f1 = index(thr, ("category", "label"), "best_f1")
acc = index(thr, ("category", "label"), "best_acc")


def rows_for(cats):
    out = []
    for name, (al, src, fl, tl) in CONFIGS.items():
        for c in cats:
            fps = (fps_speed if src == "speed" else fps_stream).get((c, fl))
            out.append([("AD" if c in AD else "LOCO"), c, name, img.get((c, al)), pix.get((c, al)), fps, f1.get((c, tl)), acc.get((c, tl))])
    return out


def mean_of(rows, col):
    v = [float(r[col]) for r in rows if r[col] not in (None, "")]
    return (st.mean(v), len(v)) if v else (None, 0)


all_rows = rows_for(AD) + rows_for(LOCO)
with open(rf"{R}\summary_final.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["set", "category", "config", "image_auroc", "pixel_auroc", "fps", "best_f1", "best_acc"])
    w.writerows(all_rows)
print(f"wrote {R}\\summary_final.csv rows={len(all_rows)}")

print("\n## means")
for s, cats in (("AD", AD), ("LOCO", LOCO)):
    for name in CONFIGS:
        rs = [r for r in all_rows if r[0] == s and r[2] == name]
        cells = [mean_of(rs, i) for i in (3, 4, 5, 6, 7)]
        print(f"{s:4s} {name:24s} " + " ".join(f"{m:.4f}(n={n})" if m is not None else "NA" for m, n in cells))

print("\n## per-category table, rmax mmse vs baseline")
for s, cats in (("AD", AD), ("LOCO", LOCO)):
    print(f"\n[{s}]")
    print("| category | baseline image / pixel | final image / pixel | final FPS | baseline FPS |")
    for c in cats:
        b = [r for r in all_rows if r[1] == c and r[2] == "baseline_fp16"][0]
        m = [r for r in all_rows if r[1] == c and r[2] == "wrn224_384_rmax_mmse"][0]
        print(f"| {c} | {float(b[3]):.4f} / {float(b[4]):.4f} | {float(m[3]):.4f} / {float(m[4]):.4f} | {float(m[5]):.1f} | {float(b[5]):.2f} |")
