"""Cut a flat light background from an illustration (border flood fill + feather).

For anime portraits on a plain white/very-light background this is exact and
instant, and unlike a neural matte it can never hallucinate foreground: only
near-white regions *connected to the border* are removed, so white highlights
inside the character survive.

Usage: python scripts/key_white_bg.py --input art.png --out rgba.png [--threshold 244]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=int, default=244)
    ap.add_argument("--feather", type=float, default=1.2)
    args = ap.parse_args()

    im = np.asarray(Image.open(args.input).convert("RGBA")).copy()
    H, W = im.shape[:2]
    rgb = im[:, :, :3].astype(np.int16)
    near = ((rgb.min(axis=2) >= args.threshold)).astype(np.uint8)

    # flood fill from every border pixel that is near-white
    ff = near.copy()
    mask = np.zeros((H + 2, W + 2), np.uint8)
    seeds = [(x, 0) for x in range(W)] + [(x, H - 1) for x in range(W)] + \
            [(0, y) for y in range(H)] + [(W - 1, y) for y in range(H)]
    for x, y in seeds:
        if ff[y, x] == 1:
            cv2.floodFill(ff, mask, (x, y), 2)
    bg = (ff == 2).astype(np.float32)

    # soft alpha: 0 in background, 1 in character, feathered across the edge
    k = max(1, int(args.feather * 4) * 2 + 1)
    soft = cv2.GaussianBlur(bg, (k, k), args.feather)
    alpha = np.clip(1.0 - soft, 0.0, 1.0)
    im[:, :, 3] = (alpha * im[:, :, 3].astype(np.float32)).astype(np.uint8)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(im).save(args.out)
    print(f"[key] {args.out} bg_removed={int(bg.sum())}px remaining_alpha={float((im[:, :, 3] > 24).mean()):.3f}")


if __name__ == "__main__":
    main()
