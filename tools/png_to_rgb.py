"""Convert an image to a raw RGB file (height x width x 3, uint8) for board/c_api/patchcore_rt and print its width and height.

Usage: python png_to_rgb.py <image.png> <out.rgb>
"""
import sys
from pathlib import Path

from PIL import Image


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: png_to_rgb.py <image> <out.rgb>", file=sys.stderr)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        im = Image.open(src).convert("RGB")
    except OSError as e:
        print(f"cannot read image {src}: {e}", file=sys.stderr)
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(im.tobytes())
    print(f"{im.width} {im.height}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
