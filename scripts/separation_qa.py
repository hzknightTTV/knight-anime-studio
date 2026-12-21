"""Localized separation QA for single artwork components.

Global IoU/coverage hide exactly the defects that matter at component
scale (speckles, halos, contaminated edges, lost strand detail).  This
module measures those defects on one RGBA component so candidates can be
compared against the original master and the best accepted version:

  speckles          detached alpha islands smaller than ``speckle_max``
                    that do not touch the main component
  transition_width  mean alpha ramp width proxy: mid-alpha band pixels per
                    boundary pixel (sharp illustrated edges ~1, feathered
                    or blurred edges >> 1)
  halo_saturation   edge-band saturation minus interior saturation
                    (neighbour-colour bleed / fringe tint)
  skin_contamination interior warm pixels (R-B > thresh) — report-only for
                    hair: silver-hair shadows are legitimately warm, so
                    this is evidence for human/gated review, never an
                    automatic purge trigger
  detail            Laplacian texture energy in the opaque interior
                    (polish_core.detail_stats)

Usage:
  python scripts/separation_qa.py --layer tex.png [--ref ref.png] [--hair]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from polish_core import detail_stats  # noqa: E402


def _components(alpha: np.ndarray):
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(
        (alpha > 20).astype(np.uint8), 8)
    return n, lbl, stats


def separation_metrics(rgba: np.ndarray, speckle_max: int = 80,
                       warmth_thresh: int = 12) -> dict:
    alpha = rgba[..., 3]
    n, lbl, stats = _components(alpha)
    if n <= 1:
        return {"pixels": 0}
    areas = stats[1:, cv2.CC_STAT_AREA]
    main = 1 + int(np.argmax(areas))
    speck = [int(a) for i, a in enumerate(areas, 1)
             if i != main and a < speckle_max]
    interior = cv2.erode((alpha > 200).astype(np.uint8),
                         np.ones((3, 3), np.uint8)).astype(bool)
    band = (alpha > 20) & (alpha < 200)
    edge = cv2.morphologyEx((alpha > 20).astype(np.uint8),
                            cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    rgb = rgba[..., :3].astype(np.int16)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    warm = rgb[..., 0] - rgb[..., 2]
    halo = 0.0
    if band.sum() > 20 and interior.sum() > 20:
        halo = round(float(sat[band].mean() - sat[interior].mean()), 2)
    skin_frac = 0.0
    if interior.sum() > 20:
        skin_frac = round(float((warm[interior] > warmth_thresh).mean()), 4)
    ds = detail_stats(rgba[..., :3].astype(np.uint8), interior) if interior.sum() > 20 else {}
    return {
        "pixels": int((alpha > 20).sum()),
        "components": int(n - 1),
        "speckle_count": len(speck),
        "speckle_px": int(sum(speck)),
        "transition_width": round(float(band.sum() / max(1, edge.sum())), 3),
        "edge_band_px": int(band.sum()),
        "halo_saturation": halo,
        "skin_contamination_frac": skin_frac,
        "detail_mean": ds.get("detail_mean", 0.0),
        "detail_median": ds.get("detail_median", 0.0),
        "flat_frac": ds.get("flat_frac", 1.0),
    }


def compare(candidate: dict, reference: dict) -> dict:
    """Localized-defect comparison; every field is candidate-vs-reference."""
    def ratio(key):
        r = reference.get(key, 0) or 0
        c = candidate.get(key, 0) or 0
        return round(float(c / r), 3) if r else None
    return {
        "speckle_px": [candidate.get("speckle_px"), reference.get("speckle_px")],
        "transition_width": [candidate.get("transition_width"), reference.get("transition_width")],
        "halo_saturation": [candidate.get("halo_saturation"), reference.get("halo_saturation")],
        "skin_contamination_frac": [candidate.get("skin_contamination_frac"),
                                    reference.get("skin_contamination_frac")],
        "detail_mean_ratio": ratio("detail_mean"),
        "flat_frac": [candidate.get("flat_frac"), reference.get("flat_frac")],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rgba = np.asarray(Image.open(a.layer).convert("RGBA"))
    m = separation_metrics(rgba)
    out = {"layer": a.layer, "metrics": m}
    if a.ref:
        ref = separation_metrics(np.asarray(Image.open(a.ref).convert("RGBA")))
        out["reference"] = a.ref
        out["reference_metrics"] = ref
        out["comparison"] = compare(m, ref)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
