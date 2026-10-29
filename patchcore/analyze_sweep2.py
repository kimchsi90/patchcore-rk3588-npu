"""Summarize results/mvtec_fp32_<tag>.csv sweeps against the anomalib baseline and the current final design (fp32).

Usage: python analyze_sweep2.py <tag> [<tag> ...]
"""
import csv
import statistics
import sys
from pathlib import Path

R = Path(r"@@ROOT_WIN@@\results")
base = {r["category"]: (float(r["image_auroc"]), float(r["pixel_auroc"])) for r in csv.DictReader(open(R / "mvtec_baseline.csv"))}
final_fp32 = {r["category"]: (float(r["image_auroc"]), float(r["pixel_auroc"])) for r in csv.DictReader(open(R / "mvtec_fused_fp32.csv"))}


def mean(d):
    return statistics.mean(v[0] for v in d.values()), statistics.mean(v[1] for v in d.values())


b, f = mean(base), mean(final_fp32)
print(f"reference anomalib baseline (15): image {b[0]:.4f} pixel {b[1]:.4f}")
print(f"reference current final design fp32 (WRN50 256, random768, 1%): image {f[0]:.4f} pixel {f[1]:.4f}\n")
for tag in sys.argv[1:]:
    rows = list(csv.DictReader(open(R / f"mvtec_fp32_{tag}.csv")))
    cats = sorted({r["category"] for r in rows})
    by = {}
    for r in rows:
        by.setdefault((r["method"], int(r["dim"]), float(r["ratio"])), {})[r["category"]] = (float(r["image_auroc"]), float(r["pixel_auroc"]))
    print(f"== {tag}: {len(cats)} categories")
    print(f"{'config':22s} {'n':>2s} {'image':>7s} {'pixel':>7s} {'d_img vs base':>13s} {'d_pix':>7s} {'worst img drop (cat)':>26s}")
    for k, d in sorted(by.items(), key=lambda kv: -mean(kv[1])[0]):
        m = mean(d)
        drops = {c: d[c][0] - base[c][0] for c in d if c in base}
        wc = min(drops, key=drops.get)
        print(f"{k[0]+' '+str(k[1])+' @'+str(k[2]):22s} {len(d):2d} {m[0]:7.4f} {m[1]:7.4f} {m[0]-b[0]:+13.4f} {m[1]-b[1]:+7.4f} {drops[wc]:+10.4f} ({wc})")
    print()
