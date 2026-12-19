"""Validate that a character illustration is fully inside the canvas - no cropping.

Run BEFORE decomposition/rigging (those are expensive and pointless on a cropped
character). For opaque illustrations the subject mask comes from rembg
(isnet-anime); for RGBA art the alpha channel is used directly.

Exit code 0 = pass, 1 = fail. Always prints a JSON summary.

Usage:
  python scripts/validate_composition.py --input art.png [--margin-frac 0.02]
      [--alpha-thresh 24] [--out-json report.json]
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--margin-frac", type=float, default=0.02,
                    help="required margin as a fraction of the short side")
    ap.add_argument("--min-margin", type=int, default=10)
    ap.add_argument("--alpha-thresh", type=int, default=24)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    im = Image.open(args.input).convert("RGBA")
    W, H = im.size
    mask = subject_mask(im, args.alpha_thresh)
    ys, xs = np.where(mask)
    rep = {"input": str(args.input), "size": [W, H]}
    if len(xs) == 0:
        rep.update(ok=False, reason="empty subject mask")
    else:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        margins = {"left": x0, "top": y0, "right": W - 1 - x1, "bottom": H - 1 - y1}
        need = max(args.min_margin, int(args.margin_frac * min(W, H)))
        min_m = min(margins.values())
        border_touch = min_m <= 1
        rep.update(ok=(min_m >= need), bbox=[x0, y0, x1, y1], margins=margins,
                   required=need, border_touch=border_touch,
                   coverage=round(float(mask.mean()), 4))
        if not rep["ok"]:
            rep["reason"] = ("subject touches the canvas border" if border_touch
                             else f"margin {min_m}px < required {need}px")
    rep["height_frac"] = (round((rep.get("bbox", [0, 0, 0, H])[3] - rep.get("bbox", [0, 0, 0, 0])[1]) / H, 3)
                          if rep.get("bbox") else 0)
    print(json.dumps(rep, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
