"""Semantic hair mask for regional hair refinement.

Hair layers from See-through are not clean: `back hair.png` also contains body
and armor pixels (the hair was painted around them), so alpha-only masking
would repaint the body. This builds a mask that is safe to refine:

  hair alpha  INTERSECT  source silhouette (small band)
              MINUS      pixels claimed by layers IN FRONT of that hair layer
                         (opaque alpha only, dilated)

Layer order matters: back hair is behind the whole body, so body layers are
excluded from it; front hair (bangs) sits above the face, so the face beneath
it must NOT erase it - only genuinely front layers (headwear) can.

The mask is a PNG evolve.py can consume directly with --region-mask.

Usage:
  python scripts/hair_mask.py --full outputs/studio/<id>/full/<id> \
      --source outputs/studio/<id>/rgba.png --out outputs/studio/<id>/hair_mask.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HAIR = ("front hair", "back hair", "mid hair")
SKIP = {"reconstruction.png", "src_img.png", "src_head.png"}

# Canonical draw order (back -> front); mirrors fidelity_composite.ORDER with
# head/ears added. Unknown layers rank just below the face.
ORDER = ["back hair", "tail", "wings", "objects", "bottomwear", "legwear", "footwear",
         "topwear", "neckwear", "handwear", "neck", "face", "head", "nose", "mouth",
         "eyewhite", "irides", "eyelash", "eyebrow", "ears", "earwear", "eyewear",
         "headwear", "front hair"]


def rank(stem: str) -> int:
    for i, n in enumerate(ORDER):
        if stem == n:
            return i
    for i, n in enumerate(ORDER):
        if n in stem or stem in n:
            return i
    return ORDER.index("head")


def load_a(p: Path) -> np.ndarray | None:
    if not p.exists():
        return None
    return np.asarray(Image.open(p).convert("RGBA"))[:, :, 3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--occluder-dilate", type=int, default=5)
    ap.add_argument("--band", type=int, default=4)
    ap.add_argument("--min-alpha", type=int, default=24)
    ap.add_argument("--body-alpha", type=int, default=128)
    args = ap.parse_args()

    d = Path(args.full)
    src_a = load_a(Path(args.source))
    if src_a is None:
        raise SystemExit(f"[hair-mask] no source alpha: {args.source}")
    H, W = src_a.shape

    layers = []
    for p in sorted(d.glob("*.png")):
        if p.name in SKIP or p.name.endswith("_depth.png") or p.name.endswith(".orig"):
            continue
        a = load_a(p)
        if a is None:
            continue
        if a.shape != src_a.shape:
            a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
        layers.append((p.stem, rank(p.stem), a))

    allowed = cv2.dilate((src_a > 20).astype(np.uint8), np.ones((args.band * 2 + 1,) * 2, np.uint8))
    out = np.zeros((H, W, 4), np.uint8)
    out[:, :, :3] = 255
    report = []
    for stem, rk, a in layers:
        if not any(k in stem for k in HAIR):
            continue
        occl = np.zeros((H, W), np.uint8)
        for other, ork, oa in layers:
            if other == stem or ork <= rk:
                continue
            occl = np.maximum(occl, (oa > args.body_alpha).astype(np.uint8))
        occl = cv2.dilate(occl, np.ones((args.occluder_dilate * 2 + 1,) * 2, np.uint8))
        m = (a > args.min_alpha) & (allowed > 0) & (occl == 0)
        n, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        keep = np.zeros_like(m)
        for area, i in sorted(((st[i, cv2.CC_STAT_AREA], i) for i in range(1, n)), reverse=True)[:8]:
            if area >= 300:
                keep |= lbl == i
        m = keep
        out[:, :, 3] = np.maximum(out[:, :, 3], (m * 255).astype(np.uint8))
        report.append((stem, int((a > args.min_alpha).sum()), int(m.sum())))

    if out[:, :, 3].max() == 0:
        raise SystemExit("[hair-mask] empty mask")
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(outp)
    for stem, raw, safe in report:
        print(f"[hair-mask] {stem:12} hair px={raw} safe px={safe} ({100.0 * safe / max(1, raw):.1f}%)")
    ys, xs = np.where(out[:, :, 3] > 0)
    print(f"[hair-mask] bbox=({xs.min()}, {ys.min()}, {xs.max()}, {ys.max()}) -> {outp}")


if __name__ == "__main__":
    main()
