"""Visually-directed artwork correction (Project POLISH separation workflow).

Automated segmentation/matting produces a starting point, not finished
artwork.  This tool executes *explicit, localized* corrections decided from
high-magnification visual inspection: traced polygons, component removals,
hole fills and edge rebuilds — never global erosion/dilation/feathering or
colour-threshold passes over a whole layer.

A correction spec (JSON, per character/layer) records every decision so the
process is reproducible:

  {
    "layer": "前髪",
    "texture_ref": "outputs/.../front_orig.png",
    "notes": "inspected 2026-12-21 at 300% checker/black; see report",
    "ops": [
      {"op": "remove_components", "max_area": 120},
      {"op": "remove_polygon", "polygon": [[x,y],...], "fill": "donor"},
      {"op": "fill_holes_in_polygon", "polygon": [[x,y],...]},
      {"op": "edge_rebuild_in_polygon", "polygon": [[x,y],...], "den_min": 0.25},
      {"op": "remove_warm_in_polygon", "polygon": [[x,y],...], "warmth_min": 10}
    ]
  }

Coordinates are texture-local pixels.  Donor fills use cv2.inpaint (Telea)
from the surrounding *same-layer* paint only — original shading is rebuilt
from neighbouring artwork, never invented globally.

Usage:
  python scripts/artist_correction.py --spec spec.json --out outdir
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))


def _poly_mask(shape, polygon) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    pts = np.asarray(polygon, np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def _donor_fill(rgba: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Inpaint RGB inside region from surrounding paint; alpha -> region max."""
    out = rgba.copy()
    if region.sum() == 0:
        return out
    filled = cv2.inpaint(rgba[..., :3].copy(), region.astype(np.uint8), 3,
                         cv2.INPAINT_TELEA)
    out[..., :3] = np.where(region[..., None], filled, out[..., :3])
    # alpha: fill holes to the neighbourhood alpha (use max alpha in region
    # boundary dilated ring, preserving the traced outer boundary)
    return out


def remove_components(rgba: np.ndarray, max_area: int = 120) -> tuple[np.ndarray, dict]:
    """Remove detached alpha islands below max_area (main component kept)."""
    out = rgba.copy()
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(
        (rgba[..., 3] > 20).astype(np.uint8), 8)
    if n <= 2:
        return out, {"removed": 0, "removed_px": 0}
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    small = [i for i in range(1, n) if i != main and stats[i, cv2.CC_STAT_AREA] <= max_area]
    mask = np.isin(lbl, small)
    out[mask] = 0
    return out, {"removed": len(small), "removed_px": int(mask.sum())}


def remove_polygon(rgba: np.ndarray, polygon, fill: str = "donor") -> tuple[np.ndarray, dict]:
    poly = _poly_mask(rgba.shape, polygon)
    if fill == "donor":
        # fill the WHOLE traced polygon (incl. already-removed warm pixels):
        # restricting to alpha>0 left the centre of a removed patch hollow
        out = _donor_fill(rgba, poly)
        ring = cv2.dilate(poly.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~poly
        a_fill = int(rgba[..., 3][ring].max()) if ring.any() else 255
        out[..., 3] = np.where(poly, a_fill, out[..., 3])
        # do not grow hair into empty background far from the silhouette:
        # pixels whose nearest original hair is >6px away keep alpha 0
        near = cv2.dilate((rgba[..., 3] > 20).astype(np.uint8),
                          np.ones((13, 13), np.uint8)).astype(bool)
        grow = poly & ~near
        out[grow] = 0
        return out, {"px": int(poly.sum()), "fill": fill, "filled_px": int((poly & ~grow).sum())}
    region = poly & (rgba[..., 3] > 0)
    out = rgba.copy()
    out[region] = 0
    return out, {"px": int(region.sum()), "fill": fill}


def fill_holes_in_polygon(rgba: np.ndarray, polygon) -> tuple[np.ndarray, dict]:
    """Fill *enclosed* transparent holes inside a traced region from donors.

    Transparent pixels connected to the polygon border (e.g. the forehead
    window between hairline tufts, where the face legitimately shows
    through) are NOT holes and are never filled.
    """
    region = _poly_mask(rgba.shape, polygon)
    holes = region & (rgba[..., 3] < 20)
    # flood the "outside" through transparent pixels starting at the polygon
    # border; whatever transparent pixels remain unreachable are enclosed
    outside = np.zeros_like(holes)
    ys, xs = np.where(region & (rgba[..., 3] < 20))
    border = region & ~cv2.erode(region.astype(np.uint8),
                                 np.ones((3, 3), np.uint8)).astype(bool)
    seeds = (border & (rgba[..., 3] < 20)).astype(np.uint8)
    if seeds.any():
        n, lbl = cv2.connectedComponents((holes | border).astype(np.uint8), 4)[:2]
        seed_labels = np.unique(lbl[seeds.astype(bool)])
        outside = np.isin(lbl, seed_labels[seed_labels > 0]) & holes
    holes = holes & ~outside
    out = _donor_fill(rgba, holes)
    ring = cv2.dilate(holes.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~holes
    a_fill = int(rgba[..., 3][ring].max()) if ring.any() else 255
    out[..., 3] = np.where(holes, a_fill, out[..., 3])
    return out, {"hole_px": int(holes.sum())}


def edge_rebuild_in_polygon(rgba: np.ndarray, polygon,
                            den_min: float = 0.25, sigma: float = 2.0) -> tuple[np.ndarray, dict]:
    """Rebuild edge-band RGB inside a traced polygon from solid interior."""
    region = _poly_mask(rgba.shape, polygon)
    a = rgba[..., 3].astype(np.float32) / 255.0
    edge = region & (rgba[..., 3] > 0) & (rgba[..., 3] < 200)
    solid = (a > 0.98).astype(np.float32)
    num = cv2.GaussianBlur(rgba[..., :3].astype(np.float32) * solid[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(solid, (0, 0), sigma)
    fill = num / np.maximum(den[..., None], 1e-3)
    edge &= den > den_min
    out = rgba.copy()
    out[..., :3] = np.where(edge[..., None], np.clip(fill, 0, 255).astype(np.uint8),
                            out[..., :3])
    return out, {"edge_px": int(edge.sum())}


def remove_warm_in_polygon(rgba: np.ndarray, polygon,
                           warmth_min: int = 10) -> tuple[np.ndarray, dict]:
    """Remove warm (skin-tinted) pixels inside a traced hairline band only."""
    region = _poly_mask(rgba.shape, polygon)
    warm = rgba[..., 0].astype(np.int16) - rgba[..., 2].astype(np.int16)
    target = region & (rgba[..., 3] > 0) & (warm > warmth_min)
    out = rgba.copy()
    out[target] = 0
    return out, {"removed_px": int(target.sum())}


def alpha_contrast_in_polygon(rgba: np.ndarray, polygon,
                              strength: float = 1.6) -> tuple[np.ndarray, dict]:
    """Steepen the alpha ramp inside a traced band (sharper illustrated edge).

    Interior (255) and exterior (0) pixels are untouched; only the existing
    ramp is steepened around mid-alpha.  No dilation/erosion/feathering.
    """
    region = _poly_mask(rgba.shape, polygon)
    band = region & (rgba[..., 3] > 0) & (rgba[..., 3] < 255)
    out = rgba.copy()
    a = out[..., 3].astype(np.float32)
    steep = np.clip((a - 128.0) * strength + 128.0, 0, 255)
    out[..., 3] = np.where(band, np.round(steep), a).astype(np.uint8)
    return out, {"band_px": int(band.sum()),
                 "alpha_changed_px": int((out[..., 3] != rgba[..., 3]).sum())}


def _flow_dirs(rgba: np.ndarray, fill_target: np.ndarray | None = None):
    """Strand direction unit vectors from the established polish_core field
    (the same orientation_field crown_split uses for flow divergence).

    When fill_target is given, orientation is propagated into the target from
    coherent neighbouring hair first (polish_core.propagate_orientation) —
    tracing with the patch's own chaotic field produces speckled fills.
    """
    from polish_core import orientation_field, propagate_orientation
    theta, coherence = orientation_field(rgba[..., :3].astype(np.uint8))
    if fill_target is not None and fill_target.any():
        theta = propagate_orientation(theta, coherence, fill_target)
    return np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32), coherence


def remove_dark_in_polygon(rgba: np.ndarray, polygon,
                           lum_max: int = 100) -> tuple[np.ndarray, dict]:
    """Remove traced dark fragments (e.g. a detached dash on the crown edge).

    Only pixels inside the traced polygon darker than lum_max are removed;
    legitimately dark strand lines outside the polygon are untouched.
    """
    region = _poly_mask(rgba.shape, polygon)
    lum = rgba[..., :3].astype(np.int16).mean(axis=2)
    target = region & (rgba[..., 3] > 0) & (lum < lum_max)
    out = rgba.copy()
    out[target] = 0
    return out, {"removed_px": int(target.sum())}


def flow_fill_polygon(rgba: np.ndarray, polygon, min_weight: float = 0.02,
                      near_px: int = 15) -> tuple[np.ndarray, dict]:
    """Reconstruct a traced patch by tracing donors along strand flow (LIC).

    Donors are solid hair pixels outside the target; each filled pixel walks
    the strand direction (both signs) until it reaches donor paint, so
    reconstructed strands continue neighbouring trajectories instead of
    smearing isotropically (cv2.inpaint).  Reuses polish_core.trace_field —
    the flow engine from crown_split/hair_polish, not a new masking system.
    """
    from polish_core import trace_field
    poly = _poly_mask(rgba.shape, polygon)
    target = poly & (rgba[..., 3] < 200)
    valid = (rgba[..., 3] > 200) & ~target
    out = rgba.copy()
    if target.sum() == 0 or valid.sum() < 20:
        return out, {"filled_px": 0}
    dx, dy, _ = _flow_dirs(rgba, fill_target=target)
    # Telea base guarantees a complete, smooth fill; flow-traced samples then
    # blend strand-directional variation over it (trace-only fills blotch
    # where donors include dark strand lines)
    base = _donor_fill(rgba, target)
    filled_any = np.zeros(target.shape, bool)
    for ch in range(3):
        vals = rgba[..., ch].astype(np.float32)
        sampled, weight, _ = trace_field(vals, valid, target, dx, dy,
                                         max_steps=200, falloff=0.015)
        hit = target & (weight > min_weight)
        blend = np.clip(weight * 0.65, 0, 0.65)[..., None] if False else np.clip(weight * 0.65, 0, 0.65)
        mixed = base[..., ch].astype(np.float32) * (1 - blend) + sampled * blend
        out[..., ch] = np.where(hit, np.clip(mixed, 0, 255).astype(np.uint8),
                                out[..., ch])
        filled_any |= hit
    # any target pixel the traces missed still gets the Telea base
    missed = target & ~filled_any
    out[..., :3] = np.where(missed[..., None], base[..., :3], out[..., :3])
    filled_any |= missed
    ring = cv2.dilate(poly.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~poly
    a_fill = int(rgba[..., 3][ring].max()) if ring.any() else 255
    k = int(near_px) * 2 + 1
    near = cv2.dilate(valid.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    fill_zone = filled_any & near
    out[..., 3] = np.where(fill_zone, a_fill, out[..., 3])
    return out, {"filled_px": int(fill_zone.sum()), "target_px": int(target.sum())}


def flow_edge_snap(rgba: np.ndarray, polygon, min_weight: float = 0.3) -> tuple[np.ndarray, dict]:
    """Rebuild traced edge-band RGB from donors traced along strand flow.

    Edge pixels sample their colour from solid interior reached by following
    the strand direction inward — strand-aligned reconstruction for damaged
    contours, replacing isotropic blur/feather behaviour.
    """
    from polish_core import trace_field
    poly = _poly_mask(rgba.shape, polygon)
    target = poly & (rgba[..., 3] > 0) & (rgba[..., 3] < 200)
    valid = rgba[..., 3] > 200
    out = rgba.copy()
    if target.sum() == 0 or valid.sum() < 20:
        return out, {"snapped_px": 0}
    dx, dy, _ = _flow_dirs(rgba, fill_target=target)
    snapped = np.zeros(target.shape, bool)
    for ch in range(3):
        vals = rgba[..., ch].astype(np.float32)
        sampled, weight, _ = trace_field(vals, valid, target, dx, dy,
                                         max_steps=80, falloff=0.03)
        hit = target & (weight > min_weight)
        out[..., ch] = np.where(hit, np.clip(sampled, 0, 255).astype(np.uint8),
                                out[..., ch])
        snapped |= hit
    return out, {"snapped_px": int(snapped.sum()), "band_px": int(target.sum())}


def flow_guide_image(rgba: np.ndarray, step: int = 14, length: int = 42) -> Image.Image:
    """Streamline guide overlay: paths following the strand flow field."""
    dx, dy, coherence = _flow_dirs(rgba)
    img = Image.new("RGBA", (rgba.shape[1], rgba.shape[0]), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    solid = rgba[..., 3] > 128
    H, W = solid.shape
    for sy in range(step // 2, H, step):
        for sx in range(step // 2, W, step):
            if not solid[sy, sx] or coherence[sy, sx] < 0.08:
                continue
            for sign in (1.0, -1.0):
                x, y = float(sx), float(sy)
                pts = [(x, y)]
                for _ in range(length):
                    ix, iy = int(round(x)), int(round(y))
                    if not (0 <= ix < W and 0 <= iy < H):
                        break
                    x += sign * float(dx[iy, ix])
                    y += sign * float(dy[iy, ix])
                    if not (0 <= int(round(x)) < W and 0 <= int(round(y)) < H):
                        break
                    if not solid[int(round(y)), int(round(x))]:
                        break
                    pts.append((x, y))
                if len(pts) > 3:
                    draw.line(pts, fill=(60, 220, 255, 110), width=1)
    return img


OPS = {
    "remove_components": lambda tex, op: remove_components(tex, int(op.get("max_area", 120))),
    "remove_polygon": lambda tex, op: remove_polygon(tex, op["polygon"], op.get("fill", "donor")),
    "fill_holes_in_polygon": lambda tex, op: fill_holes_in_polygon(tex, op["polygon"]),
    "edge_rebuild_in_polygon": lambda tex, op: edge_rebuild_in_polygon(
        tex, op["polygon"], float(op.get("den_min", 0.25))),
    "remove_warm_in_polygon": lambda tex, op: remove_warm_in_polygon(
        tex, op["polygon"], int(op.get("warmth_min", 10))),
    "alpha_contrast_in_polygon": lambda tex, op: alpha_contrast_in_polygon(
        tex, op["polygon"], float(op.get("strength", 1.6))),
    "flow_fill_polygon": lambda tex, op: flow_fill_polygon(
        tex, op["polygon"], float(op.get("min_weight", 0.02)), int(op.get("near_px", 15))),
    "flow_edge_snap": lambda tex, op: flow_edge_snap(tex, op["polygon"]),
    "remove_dark_in_polygon": lambda tex, op: remove_dark_in_polygon(
        tex, op["polygon"], int(op.get("lum_max", 100))),
}


def apply_spec(rgba: np.ndarray, spec: dict) -> tuple[np.ndarray, dict]:
    out = rgba.copy()
    report = {"layer": spec.get("layer"), "ops": []}
    for op in spec["ops"]:
        fn = OPS[op["op"]]
        out, rep = fn(out, op)
        rep = {"op": op["op"], **rep}
        if "polygon" in op:
            rep["polygon"] = op["polygon"]
        report["ops"].append(rep)
    return out, report


def guide_overlay(shape, spec: dict, rgba: np.ndarray | None = None) -> Image.Image:
    """Polygon guide image (+ optional strand-flow streamlines)."""
    img = Image.new("RGBA", (shape[1], shape[0]), (0, 0, 0, 0))
    if spec.get("flow_guide") and rgba is not None:
        img.alpha_composite(flow_guide_image(rgba))
    draw = ImageDraw.Draw(img)
    colors = {"remove_components": (255, 80, 80, 255),
              "remove_polygon": (255, 80, 80, 255),
              "fill_holes_in_polygon": (80, 200, 255, 255),
              "edge_rebuild_in_polygon": (255, 210, 80, 255),
              "alpha_contrast_in_polygon": (80, 255, 160, 255),
              "remove_warm_in_polygon": (255, 80, 255, 255)}
    for op in spec["ops"]:
        poly = op.get("polygon")
        if not poly:
            continue
        c = colors.get(op["op"], (255, 255, 255, 255))
        draw.polygon([tuple(p) for p in poly], outline=c, width=2)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--texture", default="", help="override spec texture_ref")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    tex_path = Path(a.texture or spec["texture_ref"])
    rgba = np.asarray(Image.open(tex_path).convert("RGBA"))
    corrected, report = apply_spec(rgba, spec)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(corrected).save(out / "corrected.png")
    guide_overlay(corrected.shape, spec, rgba=rgba).save(out / "guide.png")
    (out / "correction_report.json").write_text(
        json.dumps({"spec": spec, "report": report}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
