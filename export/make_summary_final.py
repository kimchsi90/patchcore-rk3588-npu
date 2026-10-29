"""Merge the board results of the final measurements into results/summary_final.csv and print the markdown tables.

Usage: python make_summary_final.py
Reads results/mvtec_board.csv (accuracy), mvtec_stream.csv (stream FPS), mvtec_speed.csv (baseline FPS), mvtec_threshold.csv (oracle best-threshold
metrics), autotune_best.csv (the head chosen per category) and realistic_threshold.csv.
Configurations (all measured on the same board with runtime 2.5.0, driver 0.9.8, fan on):
  baseline        anomalib default ONNX export + RKNN default conversion (fp16), batch 2
  rmax_mmse       224 input, 384 ch, 1% coreset, INT8 mmse, ReduceMax in the graph
  rmax_pf_mmse    the same with the projection moved in front of the layer3 upsample
  final           rmax_pf with the head chosen per category by the autotune (Conv split + Max tree on the NPU + host channel maximum)
A category whose best head is the plain rmax_pf graph uses its rmax-pf-mmse rows in the final configuration.
"""
import csv
import os
import statistics as st
import sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
AD = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
      "transistor", "wood", "zipper"]
LOCO = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
# name -> (accuracy label, fps source, fps label, threshold label)
CONFIGS = {
    "baseline": ("anomalib-default-fp16", "speed", "anomalib-default-fp16", "anomalib-default-fp16"),
    "rmax_mmse": ("rmax-mmse", "stream", "rmax-mmse", "rmax-mmse"),
    "rmax_pf_mmse": ("rmax-pf-mmse", "stream", "rmax-pf-mmse", "rmax-pf-mmse"),
    "final": ("final-mmse", "stream", "final-mmse", "final-mmse"),
}


def read(name):
    path = os.path.join(R, name + ".csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def index(rows, val):
    return {(r["category"], r["label"]): r[val] for r in rows}


board, stream, speed, thr = read("mvtec_board"), read("mvtec_stream"), read("mvtec_speed"), read("mvtec_threshold")
img, pix = index(board, "image_auroc"), index(board, "pixel_auroc")
fps_stream, fps_speed = index(stream, "fps"), index(speed, "fps")
f1, bacc = index(thr, "best_f1"), index(thr, "best_acc")
best = {r["category"]: r["best"] for r in read("autotune_best")}


# the first RKNN default conversion of grid's ONNX was broken (every output 1.0, image 0.6140); two re-conversions of the same ONNX with the same
# command gave 0.9900 / 0.9816 (equal to the CPU reference). The baseline accuracy of grid therefore uses the re-conversion rows.
BASELINE_ACCURACY_LABEL = {"grid": "anomalib-default-fp16-reconv1"}


def value(table, cat, label, name):
    """Final configuration: a category whose best head is the plain graph falls back to the rmax-pf-mmse rows."""
    if name == "final" and best.get(cat) == "pf":
        label = "rmax-pf-mmse"
    if name == "baseline" and table is not fps_speed and cat in BASELINE_ACCURACY_LABEL:
        label = BASELINE_ACCURACY_LABEL[cat]
    return table.get((cat, label))


def collect(cats):
    out = []
    for name, (al, src, fl, tl) in CONFIGS.items():
        for c in cats:
            fps = value(fps_speed if src == "speed" else fps_stream, c, fl, name)
            out.append([("AD" if c in AD else "LOCO"), c, name, value(img, c, al, name), value(pix, c, al, name), fps,
                        value(f1, c, tl, name), value(bacc, c, tl, name)])
    return out


def mean_of(rows, col):
    v = [float(r[col]) for r in rows if r[col] not in (None, "")]
    return (st.mean(v), len(v)) if v else (None, 0)


rows = collect(AD) + collect(LOCO)
with open(os.path.join(R, "summary_final.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["group", "category", "config", "image_auroc", "pixel_auroc", "fps", "best_f1", "best_acc"])
    w.writerows([["" if x is None else x for x in r] for r in rows])

sys.stdout.reconfigure(encoding="utf-8")
print("| 구성 | 그룹 | n | image AUROC | pixel AUROC | FPS 평균 | 이미지당 시간 평균(ms) | best F1 |")
print("|---|---|---|---|---|---|---|---|")
for name in CONFIGS:
    for grp in ("AD", "LOCO"):
        sel = [r for r in rows if r[0] == grp and r[2] == name]
        cells = []
        for col in (3, 4):
            m, n = mean_of(sel, col)
            cells.append("-" if m is None else f"{m:.4f}")
        m, n = mean_of(sel, 5)
        cells.append("-" if m is None else (f"{m:.1f}" if m > 20 else f"{m:.3f}"))
        ms = [1000.0 / float(r[5]) for r in sel if r[5] not in (None, "")]
        cells.append("-" if not ms else f"{st.mean(ms):.1f}")
        m, n = mean_of(sel, 6)
        cells.append("-" if m is None else f"{m:.4f}")
        n = mean_of(sel, 3)[1]
        print(f"| {name} | {grp} | {n} | " + " | ".join(cells) + " |")
print()
print("| 카테고리 | 선택된 head | baseline ms/장 | baseline image | 최종 FPS | 최종 image | 최종 pixel |")
print("|---|---|---|---|---|---|---|")
for c in AD + LOCO:
    b = fps_speed.get((c, "anomalib-default-fp16"))
    fin = value(fps_stream, c, "final-mmse", "final")
    ia = value(img, c, "final-mmse", "final")
    pa = value(pix, c, "final-mmse", "final")
    print(f"| {c} | {best.get(c, '-')} | {'-' if not b else f'{1000 / float(b):.0f}'} | {value(img, c, 'anomalib-default-fp16', 'baseline') or '-'} | "
          f"{fin or '-'} | {ia or '-'} | {pa or '-'} |")
