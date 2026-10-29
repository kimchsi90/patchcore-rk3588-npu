"""Check that every MVTec AD PNG opens and that per-category file counts match the HF listing."""
import collections
import glob

import cv2

ROOT = r"@@ROOT_WIN@@\datasets\mvtec_ad"
EXPECTED = {"bottle": 355, "cable": 466, "capsule": 460, "carpet": 486, "grid": 399, "hazelnut": 571,
            "leather": 461, "metal_nut": 428, "pill": 575, "screw": 599, "tile": 431, "toothbrush": 132,
            "transistor": 353, "wood": 386, "zipper": 510}


def main() -> int:
    bad, count, shapes = [], collections.Counter(), collections.defaultdict(set)
    for p in glob.glob(ROOT + r"\*\**\*.png", recursive=True):
        cat = p[len(ROOT) + 1:].split("\\")[0]
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            bad.append(p)
            continue
        count[cat] += 1
        shapes[cat].add(img.shape)
    print("unreadable:", bad)
    ok = not bad
    for cat in sorted(EXPECTED):
        status = "OK" if count[cat] == EXPECTED[cat] else "MISMATCH"
        ok &= status == "OK"
        print(f"{cat:11s} files={count[cat]:4d} expected={EXPECTED[cat]:4d} {status} shapes={sorted(shapes[cat])[:3]}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
