"""Clip decomposed layers to the source silhouette and de-halo their edges.

Source-fidelity-first pass: the generative decomposition may paint outside the
original artwork (alpha halo) and may invent bright greyish pixels on soft edges.
For every color layer:
  1. alpha is zeroed where the source matte has no coverage beyond a small band
     (hidden-region reconstruction inside the band is preserved),
  2. soft-edge pixels (source alpha < 220) that are brighter than the layer's
     median color and low-chroma are repainted with the nearest solid color.

Head layers are mapped through head_crop_meta.json. Originals are kept as .orig.

Usage:
  python scripts/clip_layers_to_source.py --source outputs/studio/<id>/rgba.png \
      --full outputs/studio/<id>/full/<id> --head outputs/studio/<id>/head/<id>
      [--band 6] [--dry-run]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SKIP = {"reconstruction.png", "src_img.png", "src_head.png"}


def load_source(path: Path, crop: str | None, size) -> np.ndarray:
    src = np.asarray(Image.open(path).convert("RGBA"))
    if crop:
        x0, y0, x1, y1 = [int(v) for v in crop.split(",")]
        src = src[y0:y1, x0:x1]
    if src.shape[:2] != size:
        src = cv2.resize(src, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return src


def clip_layer(layer_p: Path, source_p: Path, crop: str | None, band: int) -> dict:
    layer = np.array(Image.open(layer_p).convert("RGBA"))
    H, W = layer.shape[:2]
    src = load_source(source_p, crop, (H, W))
    la = layer[:, :, 3]
    sa = src[:, :, 3]

    stats = {"layer": layer_p.name, "cut_px": 0, "dehalo_px": 0}
    if la.max() == 0:
        return stats

    # 1. clip protrusions outside the (dilated) source silhouette
    allowed = cv2.dilate((sa > 20).astype(np.uint8), np.ones((band * 2 + 1, band * 2 + 1), np.uint8))
    cut = (la > 0) & (allowed == 0)
    if cut.any():
        la[cut] = 0
        stats["cut_px"] = int(cut.sum())

    # 2. de-halo soft edges against the source
    solid = la > 180
    if solid.sum() >= 500:
        lum = layer[:, :, :3].astype(np.float32).mean(axis=2)
        med = float(np.median(lum[solid]))
        mx = layer[:, :, :3].max(axis=2).astype(np.int16)
        mn = layer[:, :, :3].min(axis=2).astype(np.int16)
        chroma = mx - mn
        soft = (la > 10) & (la < 250) & (sa < 220)
        bad = soft & (lum > med + 55) & (chroma < 65)
        if bad.any():
            ocol = layer[:, :, :3].astype(np.float32).copy()
            omask = solid.astype(np.uint8)
            for _ in range(6):
                dil = cv2.dilate(ocol, np.ones((3, 3), np.uint8))
                dmask = cv2.dilate(omask, np.ones((3, 3), np.uint8))
                grow = (dmask > 0) & (omask == 0)
                ocol[grow] = dil[grow]
                omask = np.maximum(omask, grow.astype(np.uint8))
            layer[:, :, :3][bad] = ocol[bad].clip(0, 255).astype(np.uint8)
            stats["dehalo_px"] = int(bad.sum())

    layer[:, :, 3] = la
    orig = layer_p.with_name(layer_p.name + ".orig")
    if not orig.exists():
        orig.write_bytes(layer_p.read_bytes())
    Image.fromarray(layer).save(layer_p)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--head", default="")
    ap.add_argument("--band", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = Path(args.source)
    dirs = [("full", Path(args.full), None)]
    if args.head:
        hd = Path(args.head)
        meta = hd / "head_crop_meta.json"
        crop = ",".join(str(int(v)) for v in json.loads(meta.read_text())["box"]) if meta.exists() else None
        dirs.append(("head", hd, crop))

    total = {"cut_px": 0, "dehalo_px": 0, "layers": 0}
    for label, d, crop in dirs:
        for p in sorted(d.glob("*.png")):
            if p.name in SKIP or p.name.endswith("_depth.png") or p.name.endswith(".orig"):
                continue
            if args.dry_run:
                print(f"[clip] would process {label} {p.name}")
                continue
            st = clip_layer(p, src, crop, args.band)
            if st["cut_px"] or st["dehalo_px"]:
                print(f"[clip] {label} {st['layer']} cut={st['cut_px']} dehalo={st['dehalo_px']}", flush=True)
            total["cut_px"] += st["cut_px"]
            total["dehalo_px"] += st["dehalo_px"]
            total["layers"] += 1
    print(f"[clip] done layers={total['layers']} cut_px={total['cut_px']} dehalo_px={total['dehalo_px']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
