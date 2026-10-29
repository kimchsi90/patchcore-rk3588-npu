"""Summarize results/mvtec_fp32_all.csv and results/mvtec_baseline.csv over the 15 MVTec AD categories."""
import csv
import collections
import statistics

SWEEP = r"@@ROOT_WIN@@\results\mvtec_fp32_all.csv"
BASE = r"@@ROOT_WIN@@\results\mvtec_baseline.csv"


def main() -> int:
    rows = list(csv.DictReader(open(SWEEP)))
    cats = sorted({r["category"] for r in rows})
    print(f"categories in sweep: {len(cats)}: {cats}")
    key = lambda r: (r["method"], int(r["dim"]), float(r["ratio"]))
    by_cfg = collections.defaultdict(dict)
    for r in rows:
        by_cfg[key(r)][r["category"]] = (float(r["image_auroc"]), float(r["pixel_auroc"]), float(r["gmac"]))
    base = by_cfg[("base", 1536, 0.1)]
    print("\n== per config over all categories (mean, worst drop vs base 1536/10%, kNN GMAC mean)")
    print(f"{'config':26s} {'n':>2s} {'img_mean':>8s} {'pix_mean':>8s} {'img_worst_drop':>14s} {'pix_worst_drop':>14s} {'GMAC':>6s}")
    for k in sorted(by_cfg, key=lambda k: -statistics.mean(v[0] for v in by_cfg[k].values())):
        v = by_cfg[k]
        common = [c for c in v if c in base]
        di = [v[c][0] - base[c][0] for c in common]
        dp = [v[c][1] - base[c][1] for c in common]
        print(f"{k[0]+' '+str(k[1])+' @'+str(k[2]):26s} {len(v):2d} {statistics.mean(x[0] for x in v.values()):8.4f} "
              f"{statistics.mean(x[1] for x in v.values()):8.4f} {min(di):14.4f} {min(dp):14.4f} "
              f"{statistics.mean(x[2] for x in v.values()):6.2f}")
    print("\n== best config per category (by image AUROC, tie -> fewer GMAC)  [optimistic: chosen on the test set]")
    for c in cats:
        cand = [(k, by_cfg[k][c]) for k in by_cfg if c in by_cfg[k]]
        k, v = sorted(cand, key=lambda t: (-t[1][0], t[1][2]))[0]
        b = base[c]
        print(f"{c:11s} best={k[0]} {k[1]} @{k[2]}  img {v[0]:.4f} (base {b[0]:.4f})  pix {v[1]:.4f} (base {b[1]:.4f})  GMAC {v[2]:.2f} (base {b[2]:.2f})")
    if BASE:
        print("\n== anomalib baseline vs my base 1536/10% evaluation")
        ab = {r["category"]: r for r in csv.DictReader(open(BASE))}
        for c in cats:
            if c in ab:
                print(f"{c:11s} anomalib img {float(ab[c]['image_auroc']):.4f} pix {float(ab[c]['pixel_auroc']):.4f} | mine img {base[c][0]:.4f} pix {base[c][1]:.4f}")
        a_img = [float(ab[c]['image_auroc']) for c in cats if c in ab]
        a_pix = [float(ab[c]['pixel_auroc']) for c in cats if c in ab]
        print(f"anomalib mean over {len(a_img)}: img {statistics.mean(a_img):.4f} pix {statistics.mean(a_pix):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
