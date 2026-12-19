"""Restore a decomposed layer's colors from the original artwork.

See-through reconstructs occluded regions but can wash out colors (e.g. back hair
comes out gray). Where the source art is visible, the exact source RGB is
restored; where the region was hidden, colors are inpainted from the surrounding
visible hair so the layer stays coherent instead of gray.

Usage:
  python scripts/recolor_layer_from_source.py \
    --layer outputs/studio/<id>/full/<id>/"back hair.png" \
    --source outputs/studio/<id>/rgba.png \
    --out <same path or another file>
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="", help="defaults to overwriting --layer")
    ap.add_argument("--alpha-thresh", type=int, default=8)
    ap.add_argument("--inpaint-radius", type=int, default=6)
    ap.add_argument("--crop", default="",
                    help="x0,y0,x1,y1 source crop (for zoomed head layers), then resized to layer size")
    args = ap.parse_args()

    layer = np.asarray(Image.open(args.layer).convert("RGBA")).copy()
    src = np.asarray(Image.open(args.source).convert("RGBA"))
    if args.crop:
        x0, y0, x1, y1 = [int(v) for v in args.crop.split(",")]
        src = src[y0:y1, x0:x1]
    if src.shape[:2] != layer.shape[:2]:
        src = cv2.resize(src, (layer.shape[1], layer.shape[0]), interpolation=cv2.INTER_AREA)

    la = layer[:, :, 3]
    sa = src[:, :, 3]
    vis = (la > args.alpha_thresh) & (sa > args.alpha_thresh)
    hid = (la > args.alpha_thresh) & ~vis

    out = layer.copy()
    out[vis, :3] = src[vis, :3]

    if hid.any() and vis.any():
        # inpaint hidden RGB from the restored visible colors
        known = out[:, :, :3].copy()
        mask = hid.astype(np.uint8)
        filled = cv2.inpaint(known, mask, args.inpaint_radius, cv2.INPAINT_TELEA)
        out[hid, :3] = filled[hid, :3]
        print(f"[recolor] visible={int(vis.sum())} hidden_inpainted={int(hid.sum())}")
    else:
        print(f"[recolor] visible={int(vis.sum())} hidden={int(hid.sum())} (nothing to inpaint)")

    dest = Path(args.out or args.layer)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(dest)
    print(f"[recolor] saved {dest}")


if __name__ == "__main__":
    main()
