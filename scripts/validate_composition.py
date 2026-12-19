"""Validate that a character illustration is fully inside the canvas - no cropping.

Run BEFORE decomposition/rigging (those are expensive and pointless on a cropped
character). For opaque illustrations the subject mask comes from rembg
(isnet-anime); for RGBA art the alpha channel is used directly.

Checks
------
margin   subject must stay inside the canvas with a real margin (no border touch).
full-body (--expect full-body): additionally require
    * height_frac >= --min-height-frac  (character spans most of the canvas),
    * bbox aspect h/w >= --min-aspect   (standing humanoid, not a bust),
    * a head taper: the top band of the silhouette is clearly narrower than the
      widest band (a legs/hips-only crop fails this),
    * mask pixels in the bottom band (feet present, not cut at the ankles).

Exit code 0 = pass, 1 = fail. Always prints a JSON summary.

Usage:
  python scripts/validate_composition.py --input art.png [--expect full-body]
      [--margin-frac 0.02] [--alpha-thresh 24] [--out-json report.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def subject_mask(im: Image.Image, alpha_thresh: int) -> np.ndarray:
    if im.mode == "RGBA":
        a = np.asarray(im)[:, :, 3]
        if (a < 250).mean() > 0.02:  # meaningful transparency already present
            return a > alpha_thresh
    from rembg import new_session, remove
    out = remove(im.convert("RGBA"), session=new_session("isnet-anime"))
    return np.asarray(out)[:, :, 3] > alpha_thresh


def band_profile(mask: np.ndarray, bbox: list, bands: int = 10) -> list:
    """Width (in px) of the mask in each horizontal band of the bbox, top->bottom."""
    x0, y0, x1, y1 = bbox
    sub = mask[y0:y1 + 1, x0:x1 + 1]
    h = sub.shape[0]
    widths = []
    for i in range(bands):
        a, b = int(i * h / bands), int((i + 1) * h / bands)
        seg = sub[a:b]
        cols = np.where(seg.any(axis=0))[0]
        widths.append(int(cols.max() - cols.min() + 1) if len(cols) else 0)
    return widths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--expect", choices=["any", "full-body"], default="any")
    ap.add_argument("--margin-frac", type=float, default=0.02,
                    help="required margin as a fraction of the short side")
    ap.add_argument("--min-margin", type=int, default=10)
    ap.add_argument("--alpha-thresh", type=int, default=24)
    ap.add_argument("--min-height-frac", type=float, default=0.55,
                    help="full-body: minimum bbox height as a fraction of canvas height")
    ap.add_argument("--min-aspect", type=float, default=1.35,
                    help="full-body: minimum bbox height/width (standing humanoid; wide armor tolerated)")
    ap.add_argument("--max-head-ratio", type=float, default=0.75,
                    help="full-body: top band width / widest band must stay below this")
    ap.add_argument("--max-bottom-ratio", type=float, default=0.80,
                    help="full-body: bottom band width / widest band (legs are narrower than shoulders)")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    im = Image.open(args.input).convert("RGBA")
    W, H = im.size
    mask = subject_mask(im, args.alpha_thresh)
    ys, xs = np.where(mask)
    rep = {"input": str(args.input), "size": [W, H], "expect": args.expect}
    if len(xs) == 0:
        rep.update(ok=False, reason="empty subject mask")
    else:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        margins = {"left": x0, "top": y0, "right": W - 1 - x1, "bottom": H - 1 - y1}
        need = max(args.min_margin, int(args.margin_frac * min(W, H)))
        min_m = min(margins.values())
        border_touch = min_m <= 1
        height_frac = round((y1 - y0) / H, 3)
        width_frac = round((x1 - x0) / W, 3)
        aspect = round((y1 - y0) / max(1, x1 - x0), 3)
        widths = band_profile(mask, [x0, y0, x1, y1])
        max_w = max(widths) or 1
        head_ratio = round(widths[0] / max_w, 3)
        bottom_ratio = round(widths[-1] / max_w, 3)
        rep.update(bbox=[x0, y0, x1, y1], margins=margins, required=need,
                   border_touch=border_touch, coverage=round(float(mask.mean()), 4),
                   height_frac=height_frac, width_frac=width_frac, aspect=aspect,
                   band_widths=widths, head_ratio=head_ratio, bottom_ratio=bottom_ratio)
        failures = []
        if min_m < need:
            failures.append("subject touches the canvas border" if border_touch
                            else f"margin {min_m}px < required {need}px")
        if args.expect == "full-body":
            if height_frac < args.min_height_frac:
                failures.append(f"height_frac {height_frac} < {args.min_height_frac} (not a full body)")
            if aspect < args.min_aspect:
                failures.append(f"aspect {aspect} < {args.min_aspect} (bust/close-up framing)")
            if head_ratio > args.max_head_ratio:
                failures.append(f"head_ratio {head_ratio} > {args.max_head_ratio} (no head taper - head missing or cropped)")
            if bottom_ratio > args.max_bottom_ratio:
                failures.append(f"bottom_ratio {bottom_ratio} > {args.max_bottom_ratio} (bottom is as wide as the torso - legs missing)")
            if widths[-1] == 0:
                failures.append("no mask in the bottom band (feet missing)")
        rep["ok"] = not failures
        if failures:
            rep["reason"] = "; ".join(failures)
    print(json.dumps(rep, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
