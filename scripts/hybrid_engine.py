"""Adaptive hybrid component engine for KNIGHT Anime Studio.

V3 (knight_operator_v3) is the strongest proven production benchmark.  Later
generations each proved *some* techniques and broke others:

  V1/V3 legacy dual-group decompose ... clean face, clean legs (benchmark)
  V4 ................................. refined face, but legwear/bottomwear
                                       emitted EMPTY (alpha 0) -> the rigged
                                       lower-body texture starts at the knees
                                       (missing thighs) and V4's back-hair
                                       strands offset against the source
  V5 structure-opt split ............. 1.9x faster, good body/hair, but the
                                       head merge corrupted the face contour
                                       texture (41% covered, black band across
                                       the eyes in full/face.png -> face MAE
                                       15.3 vs V3's 5.2)

This engine never regenerates a whole character.  For every layer file
(component) of one character it builds candidates from every proven
technique, scores them against the character's own source artwork, picks the
winner per component, assembles a staging rig, gates it against the V3-derived
floors in reports/visual-baselines.json, and only then (with --apply)
promotes the winning components in place.

Candidate techniques (provenance is recorded per component):
  as-is .................. the decomposed layer as emitted
  recolor ................ repair_layers/recolor_layer_from_source (source RGB
                           where visible, inpainted where occluded)
  source-restore ......... source RGB + filled/clipped candidate alpha
                           (face-alpha hygiene + clip-to-source, combined)
  gap-fill ............... source pixels not covered by ANY layer, assigned
                           to the owning component by region band (rescues
                           empty legwear/bottomwear, face holes)
  alpha-fix .............. repair_layers face-alpha normalisation / eyewhite
                           clip, applied to the candidate
  cross-dir .............. the same-named layer from the other decompose dir
                           (full <-> head), mapped through the head crop box
  alonso-legacy .......... layers from an ALONSO legacy (non-structure-opt)
                           re-decomposition clone (--candidate-char); heavy
                           GPU work is dispatched only through studio.py's
                           device policy, which excludes HZKNIGHT's RX 6700 XT
  evolve-refine .......... optional regional refinement through the evolution
                           engine (evolve.py providers); rejected unless it
                           improves the measured score without drifting from
                           the source (--gpu-refine)

Scoring is deterministic pixel evidence only (no VLM): coverage of the
component's consensus region, colour MAE vs source on shared opaque pixels,
spill outside the dilated source silhouette, alpha solidity, and centroid
agreement with the cross-candidate consensus (a wrong-region layer such as
V5's hair-blob "eyebrow" is penalised even with source RGB).

Integration points (all existing systems, reused not duplicated):
  - asset_cache: the winning assembly is cached under a content key of the
    source + every original layer + engine version; a rerun restores it.
  - gpu_scheduler / studio.choose_device: ALONSO-only decompose dispatch.
  - evolve.py: optional regional refinement provider.
  - visual_regression: rest-composite metrics + floors gate; a defective
    baseline can no longer lower the bar (see reports/visual-baselines.json).
  - studio.py rig/register: promotion re-rigs and re-registers in place only
    after the staged candidate passes the gate; originals are backed up as
    *.pre_hybrid_<ts> and full history is preserved.

Usage:
  python scripts/hybrid_engine.py --id knight_operator_v4                 # audit+select
  python scripts/hybrid_engine.py --id knight_operator_v4 --stage         # + staging rig & gate
  python scripts/hybrid_engine.py --id knight_operator_v5 --stage --candidate-char knight_operator_v5legacy
  python scripts/hybrid_engine.py --id knight_operator_v4 --stage --apply # promote if gate passes
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import asset_cache as ac          # noqa: E402
import visual_regression as vr    # noqa: E402

ENGINE_VERSION = "hybrid-engine-v5-occlusion-contour3"
OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
CACHE_ROOT = Path(__import__("os").environ.get(
    "KNIGHT_ASSET_CACHE", str(LAB / "outputs" / ".asset-cache")))
PY = sys.executable

SKIP = {"reconstruction.png", "src_img.png", "src_head.png"}
SKIP_SUFFIX = ("_depth.png", ".orig", ".pre_hybrid", ".solid.png")

# component -> anatomy band of the character bbox (fractions of bbox height)
BANDS = {
    "face.png": "face", "head.png": "face", "eyewhite.png": "face",
    "irides.png": "face", "eyelash.png": "face", "eyebrow.png": "face",
    "nose.png": "face", "mouth.png": "face", "ears.png": "face",
    "neck.png": "face",
    "topwear.png": "torso", "handwear.png": "torso", "neckwear.png": "torso",
    "legwear.png": "legs", "bottomwear.png": "legs", "footwear.png": "legs",
}
HAIR = {"front hair.png", "back hair.png"}


# ---------------------------------------------------------------- utilities
def sha10(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


def load_rgba(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA")).copy()


def save_rgba(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def head_crop(head_dir: Path):
    meta = head_dir / "head_crop_meta.json"
    if not meta.exists():
        return None
    return [int(v) for v in json.loads(meta.read_text())["box"]]


def source_for(source: np.ndarray, crop, size) -> np.ndarray:
    """Source mapped into a layer's space (head crop -> resize), as repair does."""
    src = source
    if crop:
        x0, y0, x1, y1 = crop
        src = src[y0:y1, x0:x1]
    if src.shape[:2] != tuple(size):
        src = cv2.resize(src, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return src


def dilate(mask: np.ndarray, k: int = 6) -> np.ndarray:
    if k <= 0:
        return mask.astype(np.uint8)
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Binary mask with interior holes filled (morphological close + flood).

    Correct for shapes touching the image edge too: the closed shape itself is
    always kept, only exterior background components are excluded.
    """
    m = mask.astype(np.uint8)
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    inv = (1 - closed).astype(np.uint8)
    n, labels = cv2.connectedComponents(inv)
    if n <= 2:
        return closed.astype(bool)
    border = set(np.unique(np.concatenate(
        [labels[0], labels[-1], labels[:, 0], labels[:, -1]])).tolist())
    filled = closed.copy()
    for i in range(1, n):
        if i not in border:
            filled[labels == i] = 1
    return filled.astype(bool)


def centroid(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


# ---------------------------------------------------------------- techniques
def tech_recolor(layer: np.ndarray, src: np.ndarray) -> np.ndarray:
    out = layer.copy()
    la, sa = out[:, :, 3], src[:, :, 3]
    vis = (la > 8) & (sa > 8)
    hid = (la > 8) & ~vis
    out[vis, :3] = src[vis, :3]
    if hid.any() and vis.any():
        filled = cv2.inpaint(out[:, :, :3].copy(), hid.astype(np.uint8), 6, cv2.INPAINT_TELEA)
        out[hid, :3] = filled[hid, :3]
    return out


# Draw-order rank of full-dir layers (bundle order): back hair is drawn first,
# front hair last.  A layer's occluders are the higher-rank layers: where they
# cover the source, this layer's pixels are HIDDEN in the artwork.
LAYER_RANK = {
    "back hair.png": 0, "neck.png": 1,
    "legwear.png": 2, "bottomwear.png": 2, "footwear.png": 2,
    "topwear.png": 3, "handwear.png": 4, "ears.png": 5,
    "face.png": 6, "head.png": 6, "eyewhite.png": 6, "irides.png": 6,
    "eyelash.png": 6, "eyebrow.png": 6, "nose.png": 6, "mouth.png": 6,
    "front hair.png": 7,
}


HAIR_LAYERS = {"back hair.png", "front hair.png"}


def occluders_mask(dir_path: Path, name: str, shape) -> np.ndarray:
    """Pixels owned by higher-rank (later-drawn) layers in the same dir.

    For a hair layer, other HAIR is not an occluder for this purpose: where
    front hair hides back hair the source shows hair, so a hair-colored
    reconstruction there is correct, not contamination.  Only non-hair
    occluders (body, limbs, face, clothing) can prove that a strand carries
    foreign pixels - the leg-texture-inside-hair defect.
    """
    rank = LAYER_RANK.get(name, 3)
    is_hair = name in HAIR_LAYERS
    occ = np.zeros(shape[:2], bool)
    for p in dir_path.glob("*.png"):
        if p.name == name or p.name.endswith(SKIP_SUFFIX) or p.name in SKIP:
            continue
        if LAYER_RANK.get(p.name, 3) <= rank:
            continue
        if is_hair and p.name in HAIR_LAYERS:
            continue
        a = np.asarray(Image.open(p).convert("RGBA"))[:, :, 3] > 20
        if a.shape == occ.shape:
            occ |= a
    return occ


def contamination(layer: np.ndarray, src: np.ndarray, occ: np.ndarray) -> float:
    """Fraction of the layer's alpha hidden behind later-drawn layers whose
    RGB was copied from the source (front-component pixels inside this layer).
    Measured V4 back hair 51%, V5 74% - these surface when strands animate."""
    la = layer[:, :, 3] > 20
    if la.sum() < 100:
        return 0.0
    hidden = la & occ & (src[:, :, 3] > 20)
    if hidden.sum() < 50:
        return 0.0
    mae = float(np.abs(layer[:, :, :3][hidden].astype(np.float32)
                       - src[:, :, :3][hidden].astype(np.float32)).mean())
    # near-zero MAE at hidden pixels means the layer carries copies of the
    # occluding components' pixels, not its own hidden-region reconstruction
    copied = hidden if mae < 4 else np.zeros_like(hidden)
    return round(float(copied.sum() / la.sum()), 4)


def tech_occlusion_recolor(layer: np.ndarray, src: np.ndarray,
                           occ: np.ndarray) -> np.ndarray:
    """Recolor visible pixels from source; inpaint occluded pixels from the
    layer's OWN visible colors (never copy the occluder's pixels).  This is
    the hidden-region reconstruction principle behind LayerDiff/Cubism
    clipping: a back-hair strand must contain hair even where legs hide it
    in the source, because animation will reveal it."""
    out = layer.copy()
    la, sa = out[:, :, 3], src[:, :, 3]
    vis = (la > 8) & (sa > 8) & ~occ
    hid = (la > 8) & ~vis
    out[vis, :3] = src[vis, :3]
    if hid.any() and vis.any():
        known = out[:, :, :3].copy()
        filled = cv2.inpaint(known, hid.astype(np.uint8), 8, cv2.INPAINT_TELEA)
        out[hid, :3] = filled[hid, :3]
    return out


CONTOUR_LAYERS = {"face.png", "head.png", "ears.png", "neck.png"}


def tech_source_restore(layer: np.ndarray, src: np.ndarray, name: str = "") -> np.ndarray:
    """Source RGB inside the candidate's own alpha footprint.

    Alpha is only *expanded* (hole filling) for contour layers (face/head/
    ears/neck), where a hole is unambiguously missing skin.  For every other
    layer the footprint is unchanged - source-restoring a topwear layer must
    never swallow the arms/hair occluded beneath its filled contour.  This
    technique is a rescue for defective components only (see pick_winner);
    on a healthy layer it is worse than recolor because it discards the
    decomposition's occluded-region reconstruction.
    """
    out = layer.copy()
    allowed = dilate(src[:, :, 3] > 20, 6).astype(bool)
    if name in CONTOUR_LAYERS:
        alpha = fill_holes(layer[:, :, 3] > 20) & allowed
        out[:, :, :3] = src[:, :, :3]
        out[:, :, 3] = np.where(alpha, 255, 0).astype(np.uint8)
        # keep the soft original edge where it falls outside the filled contour
        edge = (layer[:, :, 3] > 20) & ~alpha
        out[edge, :3] = src[edge, :3]
        out[edge, 3] = layer[edge, 3]
    else:
        keep = (layer[:, :, 3] > 8) & allowed
        out[keep, :3] = src[keep, :3]
        out[:, :, 3] = np.where(keep, layer[:, :, 3], 0)
    return out


def leg_source_candidate(layer: np.ndarray, src: np.ndarray, topwear_a: np.ndarray,
                         footwear_a: np.ndarray, handwear_a: np.ndarray | None = None,
                         owned_a: np.ndarray | None = None) -> np.ndarray | None:
    """Rescue missing thighs from the source artwork (V4 measured geometry).

    V4: topwear bottom edge y=495, footwear (shins) top y=574 - the 78-row
    band between them is owned by NO rig layer (legwear/bottomwear were
    emitted alpha-empty), so the rigged lower-body texture starts at the
    knees.  A naive "uncovered by any layer" test misses this because the
    back-hair strands *behind* the legs cover the band in 2D projection.
    Per-column geometry is unambiguous: in each leg column (columns carrying
    footwear/shin alpha, dilated), the gap between the topwear hem and the
    footwear top, intersected with the source silhouette, is exactly the
    missing thigh section.
    """
    if not footwear_a.any() or not topwear_a.any():
        return None
    H, W = src.shape[:2]
    leg_cols = dilate(footwear_a.any(axis=0).reshape(1, -1).astype(np.uint8), 12)[0].astype(bool) \
        if False else cv2.dilate(footwear_a.any(axis=0).astype(np.uint8).reshape(1, -1),
                                 np.ones((1, 25), np.uint8))[0].astype(bool)
    region = np.zeros((H, W), bool)
    sa = src[:, :, 3] > 20
    for x in np.where(leg_cols)[0]:
        tcol = np.where(topwear_a[:, x])[0]
        fcol = np.where(footwear_a[:, x])[0]
        if len(tcol) == 0 or len(fcol) == 0:
            continue
        y0, y1 = int(tcol.max()) + 1, int(fcol.min())
        if y1 - y0 >= 8:
            region[y0:y1, x] = sa[y0:y1, x]
    if handwear_a is not None:
        region &= ~handwear_a
    region &= ~(topwear_a | footwear_a)
    if owned_a is not None:
        region &= ~owned_a
    n, labels, stats, cents = cv2.connectedComponentsWithStats(region.astype(np.uint8), 8)
    keep = np.zeros(region.shape, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 250 and stats[i, cv2.CC_STAT_WIDTH] >= 12:
            keep |= labels == i
    if keep.sum() < 200:
        return None
    out = layer.copy()
    add = keep & (out[:, :, 3] <= 20)
    out[add, :3] = src[add, :3]
    out[add, 3] = 255
    return out


SOLIDIFY_LAYERS = {"face.png", "eyewhite.png", "irides.png", "eyelash.png",
                   "eyebrow.png", "mouth.png", "nose.png", "ears.png"}


def tech_alpha_fix(layer: np.ndarray, name: str, irides_alpha=None) -> np.ndarray:
    out = layer.copy()
    a = out[:, :, 3]
    if name in SOLIDIFY_LAYERS:
        # V5 measured: brow/eyewhite/irides/eyelash emitted translucent
        # (median alpha 36-107 vs V3's 128-234) - they wash out in the rig.
        # Same hygiene as the face: solidify where alpha > 24 when the layer
        # is measurably soft.  Healthy layers (V3 benchmark) never fire.
        solid = a > 24
        if solid.any() and float(np.median(a[solid])) < 160:
            out[:, :, 3] = np.where(solid, 255, a)
    if name == "eyewhite.png" and irides_alpha is not None:
        ys, xs = np.where(irides_alpha > 20)
        if len(xs):
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            mx, my = max(10, int((x1 - x0) * 0.3)), max(8, int((y1 - y0) * 0.5))
            keep = np.zeros(a.shape, bool)
            keep[max(0, y0 - my):y1 + my + 1, max(0, x0 - mx):x1 + mx + 1] = True
            out[:, :, 3] = np.where(keep, a, 0)
    return out


def band_mask(shape, bbox, band: str) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    h = max(1, y1 - y0)
    fr = {"face": (0.0, 0.30), "torso": (0.22, 0.60), "legs": (0.52, 1.0)}[band]
    m = np.zeros(shape[:2], bool)
    m[int(y0 + h * fr[0]):int(y0 + h * fr[1]) + 1] = True
    return m


GAP_FILL_SLOTS = {"face.png", "head.png", "topwear.png"}


def gap_fill_candidate(layer: np.ndarray, src: np.ndarray, uncovered: np.ndarray,
                       name: str) -> np.ndarray | None:
    """Fill holes in a contour layer from uncovered source pixels.

    Restricted to contour slots (face/head/topwear) and to uncovered pixels
    adjacent to the layer's existing footprint: head-dir layers legitimately
    leave most of the crop uncovered (that's other components' territory),
    and painting that into every head layer would corrupt the rig.
    """
    if name not in GAP_FILL_SLOTS:
        return None
    band = BANDS.get(name)
    if band is None:
        return None
    ys, xs = np.where(src[:, :, 3] > 20)
    if len(xs) == 0:
        return None
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    near = dilate(layer[:, :, 3] > 20, 15).astype(bool) | fill_holes(layer[:, :, 3] > 20)
    region = uncovered & band_mask(src.shape, bbox, band) & near
    if name in ("legwear.png", "bottomwear.png"):
        # keep only substantial components near the leg columns (centre 60% of
        # the bbox width); thin side wisps are hair, not thighs
        n, labels, stats, cents = cv2.connectedComponentsWithStats(
            region.astype(np.uint8), 8)
        cx0, cx1 = bbox[0] + 0.18 * (bbox[2] - bbox[0]), bbox[0] + 0.82 * (bbox[2] - bbox[0])
        keep = np.zeros(region.shape, bool)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= 250 and stats[i, cv2.CC_STAT_WIDTH] >= 12 \
                    and cx0 <= cents[i][0] <= cx1:
                keep |= labels == i
        region = keep
    if region.sum() < 80:
        return None
    out = layer.copy()
    base = region & (out[:, :, 3] <= 20)
    out[base, :3] = src[base, :3]
    out[base, 3] = src[base, 3] if name in ("face.png", "head.png") else 255
    return out


# ---------------------------------------------------------------- scoring
def score_candidate(arr: np.ndarray, src: np.ndarray, expected: np.ndarray,
                    consensus_centroid, shape_ref, valid: np.ndarray | None = None) -> dict:
    a = arr[:, :, 3]
    vis = a > 20
    sa = src[:, :, 3] > 20
    if valid is None:
        valid = np.ones(a.shape, bool)
    # MAE over every visible pixel on opaque source: a translucent layer must
    # not escape the colour penalty merely by being faint (V5's washed eyes).
    # `valid` excludes pixels hidden behind later-drawn layers, where the
    # source shows the occluder, not this layer (back-hair scoring).
    shared = vis & (src[:, :, 3] > 180) & valid
    mae = float(np.abs(arr[:, :, :3][shared].astype(np.float32)
                       - src[:, :, :3][shared].astype(np.float32)).mean()) if shared.sum() >= 50 else None
    exp_v = expected & valid if expected is not None else None
    cov = float((vis & exp_v).sum() / max(1, int(exp_v.sum()))) if exp_v is not None else 0.0
    spill = int((vis & (dilate(sa, 6) == 0)).sum())
    solidity = float(np.median(a[vis])) if vis.any() else 0.0
    blob = shape_ref  # expected area for scale sanity
    cent = centroid(vis)
    cent_pen = 0.0
    if consensus_centroid and cent and blob:
        # distance in units of the expected region's equivalent radius
        r = max(6.0, (blob / 3.14159) ** 0.5)
        d = ((cent[0] - consensus_centroid[0]) ** 2 + (cent[1] - consensus_centroid[1]) ** 2) ** 0.5
        cent_pen = float(min(1.0, d / (3.0 * r)))
    mae_pen = 0.0 if mae is None else min(1.0, mae / 30.0)
    spill_pen = min(1.0, spill / max(1.0, 0.25 * max(1, int(vis.sum()))))
    score = round(0.42 * cov + 0.28 * (1 - mae_pen) + 0.12 * (solidity / 255.0)
                  + 0.08 * (1 - spill_pen) + 0.10 * (1 - cent_pen), 4)
    return {"score": score, "coverage": round(cov, 4),
            "mae": None if mae is None else round(mae, 2),
            "spill_px": spill, "solidity": round(solidity, 1),
            "centroid_penalty": round(cent_pen, 3), "visible_px": int(vis.sum())}


# ---------------------------------------------------------------- assembly
def color_layers(d: Path) -> list[Path]:
    if not d.exists():
        return []
    return [p for p in sorted(d.glob("*.png"))
            if p.name not in SKIP and not p.name.endswith(SKIP_SUFFIX)]


def uncovered_mask(full_dir: Path, src: np.ndarray, crop=None) -> np.ndarray:
    union = np.zeros(src.shape[:2], bool)
    for p in color_layers(full_dir):
        a = np.asarray(Image.open(p).convert("RGBA"))[:, :, 3] > 20
        if a.shape != union.shape:
            a = cv2.resize(a.astype(np.uint8), (union.shape[1], union.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        union |= a
    return (src[:, :, 3] > 20) & ~dilate(union, 3).astype(bool)


RESCUE_TECHNIQUES = {"source-restore", "gap-fill", "gap-fill+recolor",
                     "leg-source", "cross-dir", "evolve-refine"}
SAFE_TECHNIQUES = {"as-is", "recolor", "alpha-fix"}


def pick_winner(scored: dict) -> tuple:
    """Choose a technique per component without churning healthy layers.

    Safe techniques (same alpha footprint: as-is / recolor / alpha-fix) may
    win by any margin - they are the proven production passes.  Rescue
    techniques *change the footprint or the pixels wholesale* and trivially
    score MAE 0 against the source, so they may only win when the as-is
    component is measurably defective (empty, translucent, high drift, or
    missing most of its consensus region) and by a clear margin.  A fresh
    ALONSO legacy decomposition is a normal candidate (margin 0.03).
    Legitimately empty slots (wings/objects on a character that has none)
    stay as-is: no candidate with real coverage exists to rescue them.
    """
    def sc(t):
        return scored.get(t, {}).get("score", -1.0)
    base = scored.get("as-is", {})
    defective = (base.get("visible_px", 0) == 0
                 or base.get("solidity", 255) < 180
                 or (base.get("mae") or 0) > 12
                 or base.get("coverage", 1.0) < 0.85)
    safe = [t for t in scored if t in SAFE_TECHNIQUES or t.startswith("polish-")]
    winner = max(safe, key=lambda t: sc(t)) if safe else "as-is"
    # recolor/alpha-fix must beat as-is by a hair to churn a file at all
    if winner != "as-is" and sc(winner) < sc("as-is") + 0.005:
        winner = "as-is"
    for tech, s in scored.items():
        if tech in SAFE_TECHNIQUES or tech.startswith("polish-") or s.get("visible_px", 0) < 50:
            continue
        margin = 0.03 if tech.startswith("alonso-legacy") else 0.08
        if tech in RESCUE_TECHNIQUES and not defective:
            continue
        if s["score"] > sc(winner) + margin:
            winner = tech
    return winner, bool(defective)


def build_candidates(cid: str, extra_chars: list[str], gpu_refine: bool,
                     provider: str, polish: bool = False) -> dict:
    """Score every component; return {label/name: {winner, candidates, ...}}."""
    char = OUT / cid
    source = load_rgba(char / "rgba.png")
    dirs = {}
    for label in ("full", "head"):
        d = char / label / cid
        if d.exists():
            dirs[label] = (d, head_crop(d) if label == "head" else None)
    # consensus centroids per (label,name) from BOTH dirs' as-is layers (full space)
    stage = Path(__import__("tempfile").mkdtemp(prefix="hybrid_cand_"))
    report = {}
    for label, (d, crop) in dirs.items():
        src = source_for(source, crop, (1024, 1024)) if label == "head" else source
        unc = uncovered_mask(d, src)
        other_label = "head" if label == "full" else "full"
        other_dir = dirs.get(other_label, (None, None))[0]
        other_crop = dirs.get(other_label, (None, None))[1] if other_dir else None
        for p in color_layers(d):
            name = p.name
            base = load_rgba(p)
            src_l = source_for(source, crop, base.shape[:2])
            cands: dict[str, np.ndarray] = {"as-is": base}
            cands["recolor"] = tech_recolor(base, src_l)
            sr = tech_source_restore(base, src_l, name)
            if not np.array_equal(sr, base):
                cands["source-restore"] = sr
            if label == "full" and name in ("legwear.png", "bottomwear.png"):
                def _alpha(en):
                    ep = d / en
                    return load_rgba(ep)[:, :, 3] > 20 if ep.exists() else np.zeros(base.shape[:2], bool)
                lg = leg_source_candidate(base, src_l, _alpha("topwear.png"),
                                          _alpha("footwear.png"), _alpha("handwear.png"),
                                          owned_a=_alpha("legwear.png") | _alpha("bottomwear.png"))
                if lg is not None:
                    cands["leg-source"] = lg
            af = tech_alpha_fix(base, name,
                                load_rgba(d / "irides.png")[:, :, 3]
                                if (d / "irides.png").exists() else None)
            if not np.array_equal(af, base):
                cands["alpha-fix"] = af
            occ = occluders_mask(d, name, base.shape)
            contam = contamination(base, src_l, occ)
            if occ.any() and contam > 0.01:
                oc = tech_occlusion_recolor(base, src_l, occ)
                if not np.array_equal(oc, base):
                    cands["occlusion-recolor"] = oc
            if polish:
                try:
                    from component_polish import polish_component
                    po, prep = polish_component(base, name, source=src_l,
                                                occluders=occ if occ.any() else None)
                    if prep.get("improved") and not np.array_equal(po, base):
                        cands["polish-" + prep["profile"]] = po
                except Exception as exc:  # a failing polish must never kill the engine
                    print(f"[hybrid] polish unavailable for {name}: {exc}", flush=True)
            valid = ~dilate(occ, 2).astype(bool) if occ.any() else None
            gf = gap_fill_candidate(base, src_l, unc, name)
            if gf is not None:
                cands["gap-fill"] = gf
                cands["gap-fill+recolor"] = tech_recolor(gf, src_l)
            # cross-dir candidate mapped into this slot's space.  Only facial
            # feature layers have an authoritative other-dir version (the 2x
            # head pass); for body slots the other dir mostly holds unrelated
            # crop content (e.g. head/tail.png is hair) and must not candidacy.
            FEATURE_LAYERS = {"face.png", "head.png", "eyewhite.png", "irides.png",
                              "eyelash.png", "eyebrow.png", "nose.png", "mouth.png",
                              "ears.png", "neck.png"}
            if name in FEATURE_LAYERS and other_dir and (other_dir / name).exists():
                oarr = load_rgba(other_dir / name)
                if label == "head":   # full -> head crop space
                    if crop:
                        x0, y0, x1, y1 = crop
                        cc = cv2.resize(oarr[y0:y1, x0:x1],
                                        (base.shape[1], base.shape[0]),
                                        interpolation=cv2.INTER_AREA)
                        cands["cross-dir"] = cc
                else:                 # head -> full canvas space
                    if other_crop:
                        x0, y0, x1, y1 = other_crop
                        up = cv2.resize(oarr, (x1 - x0, y1 - y0),
                                        interpolation=cv2.INTER_AREA)
                        canvas = np.zeros_like(base)
                        canvas[y0:y1, x0:x1] = up
                        cands["cross-dir"] = canvas
            # ALONSO legacy re-decomposition clones (same artwork, other technique)
            for xc in extra_chars:
                for xlabel in ("full", "head"):
                    xp = OUT / xc / xlabel / xc / name
                    if xp.exists() and xlabel == label:
                        cands[f"alonso-legacy:{xc}"] = load_rgba(xp)
            if gpu_refine and name in ("face.png", "head.png"):
                ev = evolve_refine_candidate(sr, provider, stage)
                if ev is not None:
                    cands["evolve-refine"] = ev
            # expected region: consensus of candidate alphas (majority >=2),
            # falling back to the union when candidates structurally disagree
            # (e.g. an empty legwear vs its leg-source rescue - only one vote)
            votes = np.zeros(base.shape[:2], np.int32)
            for arr in cands.values():
                votes += (arr[:, :, 3] > 20)
            union = votes >= 1
            majority = votes >= 2
            if majority.sum() < 0.2 * max(1, union.sum()):
                majority = union
            expected = majority & (src_l[:, :, 3] > 20)
            cons = centroid(expected)
            scored = {}
            files = {}
            for tech, arr in cands.items():
                s = score_candidate(arr, src_l, expected, cons, int(expected.sum()),
                                    valid=valid)
                scored[tech] = s
                fp = stage / label / name.replace(" ", "_") / f"{tech}.png"
                fp = fp.with_name(fp.stem.replace(":", "_") + ".png")
                save_rgba(arr, fp)
                files[tech] = str(fp)
            winner, defective = pick_winner(scored)
            # Contamination forcing for HAIR only: on visible pixels
            # occlusion-recolor ties with recolor by construction, so score
            # margins cannot see the defect - but strands carrying leg/torso
            # pixels surface as soon as the hair animates (user-reported
            # "leg texture pasted onto the hair").  Facial layers keep it as an
            # ordinary rescue candidate: their hidden region under the bangs is
            # skin-from-shadow, not a proven foreign-texture defect.
            if contam >= 0.08 and name in HAIR_LAYERS and "occlusion-recolor" in scored:
                winner = "occlusion-recolor"
                defective = True
            report[f"{label}/{name}"] = {
                "winner": winner, "winner_score": scored[winner]["score"],
                "as_is_score": scored.get("as-is", {}).get("score"),
                "defective_as_is": defective, "contamination": contam,
                "candidates": scored, "files": files,
                "empty_as_is": bool((base[:, :, 3] <= 20).all()),
            }
    shutil.rmtree(stage, ignore_errors=True) if False else None
    return report


def evolve_refine_candidate(face_arr: np.ndarray, provider: str, stage: Path):
    """Optional evolve.py regional refinement; None when unavailable."""
    try:
        import evolve
        inp = stage / "evo_in.png"
        outp = stage / "evo_out.png"
        save_rgba(face_arr, inp)
        args = argparse.Namespace(prompt="masterpiece, best quality, anime face, detailed eyes, clean skin",
                                  negative="blurry, deformed", denoise=0.28, refiner=0.3,
                                  cfg=5.5, seed=42, steps=28, model="sdxl_base_refiner",
                                  weight_mode="plain")
        runner = {"mock": evolve.run_mock, "comfyui": evolve.run_comfyui}.get(provider, evolve.run_alonso)
        r = runner(inp, outp, args)
        if r.get("ok") and outp.exists():
            return load_rgba(outp)[:, :, :3].astype(np.uint8) if False else _with_alpha(load_rgba(outp), face_arr)
        return None
    except Exception as exc:  # provider down etc. - candidate simply absent
        print(f"[hybrid] evolve-refine unavailable ({provider}): {exc}", flush=True)
        return None


def _with_alpha(refined: np.ndarray, orig: np.ndarray) -> np.ndarray:
    out = orig.copy()
    h, w = orig.shape[:2]
    r = refined
    if r.shape[:2] != (h, w):
        r = cv2.resize(r, (w, h), interpolation=cv2.INTER_AREA)
    out[:, :, :3] = r[:, :, :3]
    return out


def audit_bundle(k2d: Path, char_root: Path, cid: str) -> dict:
    """Bundle-model audit: rig geometry/provenance defects that rest-composite
    metrics alone miss (waist split, contour coverage, strand contamination).
    Returns {defects: [...], checks: {...}} - used as a promotion gate and by
    the production-sheet generator."""
    import io as _io
    from k2d_bundle import read_bundle
    defects, checks = [], {}
    try:
        raw, jl, model = read_bundle(Path(k2d))
    except Exception as exc:
        return {"defects": [f"bundle unreadable: {exc}"], "checks": checks}
    payload = raw[8 + jl:]
    W, H = model.get("size") or [2048, 2048]
    by_name = {L.get("name"): L for L in model["layers"]}
    waist = model.get("waistY")
    checks["waistY"] = waist
    leg = by_name.get("下装")
    top = by_name.get("上衣")
    if leg is not None:
        checks["lowerwear_box"] = [leg["x"], leg["y"], leg["w"], leg["h"]]
        if waist is not None and abs(leg["y"] - waist) > 60:
            defects.append(f"waistY {waist} vs 下装 top {leg['y']} differ by "
                           f"{abs(leg['y']-waist)}px (>60): limb split misaligned with lower-body texture")
        if top is not None and leg["y"] > top["y"] + top["h"] + 40:
            defects.append(f"rig thigh gap: 下装 top {leg['y']} is below 上衣 bottom "
                           f"{top['y']+top['h']} by {leg['y']-(top['y']+top['h'])}px - thighs missing from the rig")
    contour = by_name.get("輪郭ベース")
    if contour is not None:
        try:
            tex = np.asarray(Image.open(_io.BytesIO(
                payload[contour["off"]:contour["off"] + contour["len"]])).convert("RGBA"))
            cov = float((tex[..., 3] > 20).mean())
            checks["contour_coverage"] = round(cov, 3)
            # Expected coverage = filled visible-skin shape (face+head union)
            # in the same box: a full-bang style legitimately has less visible
            # forehead than V3's parting, so judge holes relative to the shape.
            exp_cov = None
            _fd = char_root / "full" / cid
            if (_fd / "face.png").exists():
                _u = np.zeros((tex.shape[0], tex.shape[1]), bool)
                for _fn in ("face.png", "head.png"):
                    _p = _fd / _fn
                    if _p.exists():
                        _a = load_rgba(_p)[:, :, 3] > 20
                        _a_big = cv2.resize(_a.astype(np.uint8), (W, H),
                                            interpolation=cv2.INTER_NEAREST).astype(bool)
                        _x, _y = int(contour["x"]), int(contour["y"])
                        _u |= fill_holes(_a_big[_y:_y + tex.shape[0], _x:_x + tex.shape[1]])
                if _u.size:
                    exp_cov = float(_u.mean())
            checks["contour_expected_coverage"] = None if exp_cov is None else round(exp_cov, 3)
            if cov < 0.40 or (exp_cov is not None and cov < exp_cov - 0.15):
                defects.append(f"face contour texture coverage {cov:.2f} vs expected "
                               f"{exp_cov if exp_cov is None else round(exp_cov,2)} (corrupted face)")
        except Exception:
            pass
    # strand contamination: strand texture pixels where front layers own the
    # source must still be hair-colored (inpainted), not copies of the front
    full_dir = char_root / "full" / cid
    if full_dir.exists() and (full_dir / "back hair.png").exists():
        src_path = char_root / "rgba.png"
        if not src_path.exists():
            src_path = OUT / cid / "rgba.png"
        src = load_rgba(src_path)
        if src.shape[0] != H:
            src = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
        occ = occluders_mask(full_dir, "back hair.png",
                             load_rgba(full_dir / "back hair.png").shape)
        occ_big = cv2.resize(occ.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        for sname in ("後髪右束", "後髪左束", "後頭部"):
            L = by_name.get(sname)
            if L is None:
                continue
            try:
                tex = np.asarray(Image.open(_io.BytesIO(
                    payload[L["off"]:L["off"] + L["len"]])).convert("RGBA"))
            except Exception:
                continue
            x, y, w, h = int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"])
            if x < 0 or y < 0 or x + w > W or y + h > H or tex.shape[:2] != (h, w):
                continue
            ta = tex[..., 3] > 20
            occ_box = occ_big[y:y + h, x:x + w]
            src_box = src[y:y + h, x:x + w]
            hidden = ta & occ_box & (src_box[..., 3] > 20)
            if hidden.sum() >= 200:
                mae = float(np.abs(tex[..., :3][hidden].astype(np.float32)
                                   - src_box[..., :3][hidden].astype(np.float32)).mean())
                checks[f"{sname}_hidden_mae_vs_source"] = round(mae, 1)
                if mae < 4:
                    defects.append(f"strand {sname} carries copied front-component pixels "
                                   f"({int(hidden.sum())}px, MAE {mae:.1f} vs source at occluded pixels) - "
                                   "leg/torso texture inside hair")
    checks["layers"] = len(model["layers"])
    if len(model["layers"]) < 28:
        defects.append(f"only {len(model['layers'])} bundle layers (benchmark rigs have 30)")
    return {"defects": defects, "checks": checks}


# ---------------------------------------------------------------- staging rig
def bundle_metrics(k2d: Path, source_rgba: Path) -> dict | None:
    """Rest-composite metrics vs this character's source (visual_regression math)."""
    sys.path.insert(0, str(SCRIPTS))
    from render_k2d import render_bundle
    canvas, model, _ = render_bundle(Path(k2d))
    W, H = model.get("size") or [2048, 2048]
    src = np.asarray(Image.open(source_rgba).convert("RGBA").resize((W, H),
                        Image.Resampling.LANCZOS), dtype=np.float32)
    rend = canvas * 255.0
    sa, ra = src[..., 3] > 20, rend[..., 3] > 20
    union = int((sa | ra).sum())
    iou = float((sa & ra).sum() / union) if union else 0.0
    ys, _ = np.where(sa | ra)
    y0, y1 = (int(ys.min()), int(ys.max())) if len(ys) else (0, H - 1)
    ch = max(1, y1 - y0)
    regions = {}
    for name, f0, f1 in vr.REGIONS:
        ry0, ry1 = int(y0 + ch * f0), int(y0 + ch * f1)
        sm, rm = sa[ry0:ry1], ra[ry0:ry1]
        cov = float((rm & sm).sum() / max(1, int(sm.sum())))
        both = sm & rm
        mae = float(np.abs(src[ry0:ry1, :, :3][both] - rend[ry0:ry1, :, :3][both]).mean()) if both.sum() else 255.0
        regions[name] = {"coverage": round(cov, 4), "mae": round(mae, 2)}
    return {"iou": round(iou, 4), "regions": regions}


def gate_metrics(cur: dict, base: dict | None, floors: dict | None, doc: dict) -> list:
    problems = vr.compare(cur, base, floors=floors)
    return problems


# bundle layer name -> staged layer file(s) whose canvas-space crop is the
# texture this rig slot should carry (proven mappings: 輪郭ベース <- full/face,
# strand bundles <- back hair; eyes/brows from the 2x head pass).
BUNDLE_SOURCES = {
    "後頭部": ("full", "back hair.png"), "後髪右束": ("full", "back hair.png"),
    "後髪左束": ("full", "back hair.png"), "前髪": ("full", "front hair.png"),
    "輪郭ベース": ("full", "face.png"), "頬": ("full", "face.png"),
    "鼻": ("head", "nose.png"), "首": ("full", "neck.png"),
    "右耳": ("head", "ears.png"), "左耳": ("head", "ears.png"),
    "白目R": ("head", "eyewhite.png"), "白目L": ("head", "eyewhite.png"),
    "瞳ベースR": ("head", "irides.png"), "瞳ベースL": ("head", "irides.png"),
    "上まぶた肌R": ("head", "face.png"), "上まぶた肌L": ("head", "face.png"),
    "下まつ毛R": ("head", "eyelash.png"), "下まつ毛L": ("head", "eyelash.png"),
    "上まつ毛R": ("head", "eyelash.png"), "上まつ毛L": ("head", "eyelash.png"),
    "眉R": ("head", "eyebrow.png"), "眉L": ("head", "eyebrow.png"),
    "上衣": ("full", "topwear.png"), "腕R": ("full", "handwear.png"),
    "腕L": ("full", "handwear.png"),
}


def _canvas_image(root: Path, cid: str, label: str, name: str, W: int, H: int,
                  crop):
    """Layer file mapped to bundle canvas space (2048) as an RGBA PIL image."""
    p = root / label / cid / name
    if not p.exists():
        return None
    im = Image.open(p).convert("RGBA")
    if label == "head" and crop:
        x0, y0, x1, y1 = crop
        sx, sy = W / 2048.0, H / 2048.0
        bx0, by0, bx1, by1 = int(round(x0 * 2 * sx)), int(round(y0 * 2 * sy)), \
            int(round(x1 * 2 * sx)), int(round(y1 * 2 * sy))
        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        canvas.paste(im.resize((max(1, bx1 - bx0), max(1, by1 - by0)),
                                Image.Resampling.LANCZOS), (bx0, by0))
        return canvas
    if im.size != (W, H):
        im = im.resize((W, H), Image.Resampling.LANCZOS)
    return im


def bundle_patch(k2d: Path, root: Path, cid: str, source_rgba: Path) -> dict:
    """Audit-drive surgical bundle texture patches from staged layer crops.

    Forge's strand/contour rebuild can shift textures away from their source
    layers (V4: bundle IoU 0.827 vs layer-composite 0.974; V5: corrupted face
    contour).  For each mapped bundle texture we measure MAE/coverage against
    the exact crop of its source layer; only divergent textures are patched
    (k2d_bundle.patch_bundle verifies every untouched texture byte-identical).
    The patch is kept only if rest metrics improve with no region regression.
    Returns {patched: [idx], before, after, kept}.
    """
    import io as _io
    from k2d_bundle import patch_bundle, read_bundle
    k2d = Path(k2d)
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    W, H = model.get("size") or [2048, 2048]
    crop = head_crop(root / "head" / cid)
    src = np.asarray(Image.open(source_rgba).convert("RGBA").resize((W, H),
                         Image.Resampling.LANCZOS), dtype=np.float32)
    sa = src[..., 3] > 20
    cache: dict = {}
    legs_comp = None
    # Hair-only strand canvas: back-hair pixels hidden behind later-drawn
    # layers are inpainted from hair itself, never copied from the occluder
    # (leg pixels inside hair strands surface as soon as strands sway).
    hair_clean = None
    _bh_p = root / "full" / cid / "back hair.png"
    if _bh_p.exists():
        _bh = load_rgba(_bh_p)
        _src1024 = load_rgba(source_rgba)
        if _src1024.shape != _bh.shape:
            _src1024 = cv2.resize(_src1024, (_bh.shape[1], _bh.shape[0]),
                                  interpolation=cv2.INTER_AREA)
        _occ = occluders_mask(root / "full" / cid, "back hair.png", _bh.shape)
        _clean = tech_occlusion_recolor(_bh, _src1024, _occ)
        hair_clean = Image.fromarray(_clean).resize((W, H), Image.Resampling.LANCZOS)
    # Contour canvas: filled face oval (source-restore) with the under-bang
    # region inpainted from skin (occlusion-recolor vs front hair), so the
    # contour texture is a complete skin oval like the V3 benchmark (cov .68)
    # instead of a holed crop (V5 pre-fix cov .41-.50).
    contour_clean = None
    _fc_p = root / "full" / cid / "face.png"
    if _fc_p.exists():
        _fc = load_rgba(_fc_p)
        _src1024 = load_rgba(source_rgba)
        if _src1024.shape != _fc.shape:
            _src1024 = cv2.resize(_src1024, (_fc.shape[1], _fc.shape[0]),
                                  interpolation=cv2.INTER_AREA)
        # contour alpha = filled union(face, head) oval (the full skin dome,
        # including forehead under the bangs); RGB = source skin where the
        # hair layers do not cover it, inpainted skin beneath the bangs.
        _union = _fc[:, :, 3] > 20
        _hd_p = root / "full" / cid / "head.png"
        if _hd_p.exists():
            _union |= load_rgba(_hd_p)[:, :, 3] > 20
        _oval = fill_holes(_union) & dilate(_src1024[:, :, 3] > 20, 6).astype(bool)
        _restored = _src1024.copy()
        _restored[:, :, 3] = np.where(_oval, 255, 0).astype(np.uint8)
        _hair_occ = np.zeros(_fc.shape[:2], bool)
        for _hn in ("front hair.png", "back hair.png"):
            _hp = root / "full" / cid / _hn
            if _hp.exists():
                _hair_occ |= load_rgba(_hp)[:, :, 3] > 20
        _fclean = tech_occlusion_recolor(_restored, _src1024, _hair_occ)
        contour_clean = Image.fromarray(_fclean).resize((W, H), Image.Resampling.LANCZOS)
    before = bundle_metrics(k2d, source_rgba)
    repl, audit = {}, {}
    tmp = root / "bundle_patch_tex"
    tmp.mkdir(exist_ok=True)
    for i, L in enumerate(model["layers"]):
        name = L.get("name")
        if name == "下装":
            if legs_comp is None:
                combo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                for ln in ("legwear.png", "bottomwear.png", "footwear.png"):
                    im = _canvas_image(root, cid, "full", ln, W, H, None)
                    if im is not None:
                        combo.alpha_composite(im)
                legs_comp = combo
            cand_im = legs_comp
        elif name in ("後頭部", "後髪右束", "後髪左束") and hair_clean is not None:
            cand_im = hair_clean
        elif name == "輪郭ベース" and contour_clean is not None:
            cand_im = contour_clean
        elif name in BUNDLE_SOURCES:
            label, fn = BUNDLE_SOURCES[name]
            key = (label, fn)
            if key not in cache:
                cache[key] = _canvas_image(root, cid, label, fn, W, H, crop)
            cand_im = cache[key]
            if cand_im is None and label == "head":
                cache[key] = _canvas_image(root, cid, "full", fn, W, H, None)
                cand_im = cache[key]
        else:
            continue
        if cand_im is None:
            continue
        x, y, w, h = int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"])
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > W or y + h > H:
            continue
        try:
            tex = np.asarray(Image.open(_io.BytesIO(
                payload[L["off"]:L["off"] + L["len"]])).convert("RGBA"), dtype=np.float32)
        except Exception:
            continue
        cand = np.asarray(cand_im.crop((x, y, x + w, y + h)), dtype=np.float32)
        if tex.shape != cand.shape:
            continue
        ta, ca = tex[..., 3] > 20, cand[..., 3] > 20
        both = ta & ca
        mae = float(np.abs(tex[..., :3][both] - cand[..., :3][both]).mean()) if both.sum() >= 30 else None
        box_sa = sa[y:y + h, x:x + w]
        tex_cov = float((ta & box_sa).sum() / max(1, int(box_sa.sum())))
        cand_cov = float((ca & box_sa).sum() / max(1, int(box_sa.sum())))
        divergent = bool((mae is not None and mae > 8) or tex_cov < cand_cov - 0.15)
        audit[i] = {"name": name, "mae": None if mae is None else round(mae, 2),
                    "tex_cov": round(tex_cov, 3), "cand_cov": round(cand_cov, 3),
                    "divergent": divergent}
        if divergent:
            fp = tmp / f"tex{i}.png"
            cand_im.crop((x, y, x + w, y + h)).save(fp)
            repl[i] = fp
    if not repl:
        return {"patched": [], "before": before, "after": before, "kept": False,
                "audit": audit}
    out = k2d.with_name(k2d.stem + ".bundlepatched.k2d")
    try:
        patch_bundle(k2d, repl, out)
    except Exception as exc:
        return {"patched": [], "before": before, "after": before, "kept": False,
                "audit": audit, "error": str(exc)}
    after = bundle_metrics(out, source_rgba)
    worse = any(after["regions"][r]["mae"] > before["regions"][r]["mae"] * 1.25 + 2
                or after["regions"][r]["coverage"] < before["regions"][r]["coverage"] - 0.05
                for r in before["regions"])
    kept = bool(after["iou"] > before["iou"] + 0.002 and not worse)
    print(f"[hybrid] bundle-patch: {len(repl)} divergent textures {sorted(repl)} "
          f"iou {before['iou']} -> {after['iou']} kept={kept}", flush=True)
    if kept:
        out.replace(k2d)
    else:
        out.unlink(missing_ok=True)
    return {"patched": sorted(repl), "before": before, "after": after if kept else before,
            "kept": kept, "audit": audit}


def stage_rig(cid: str, winners: dict, stage_root: Path) -> Path:
    """Assemble winning layers into stage_root, repair+open-mouth+rig there."""
    char = OUT / cid
    for label in ("full", "head"):
        src_dir = char / label / cid
        if not src_dir.exists():
            continue
        dst_dir = stage_root / label / cid
        dst_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                shutil.copy2(p, dst_dir / p.name)
        for key, info in winners.items():
            lab_, name = key.split("/", 1)
            if lab_ == label and info["winner"] != "as-is":
                src_f = Path(info["files"][info["winner"]])
                if src_f.exists():
                    shutil.copy2(src_f, dst_dir / name)
    # proven repair pass (recolor then clip) on the staging copy
    full_d, head_d = stage_root / "full" / cid, stage_root / "head" / cid
    for script in ("repair_layers.py", "clip_layers_to_source.py"):
        cmd = [PY, str(SCRIPTS / script), "--source", str(char / "rgba.png"),
               "--full", str(full_d)]
        if head_d.exists():
            cmd += ["--head", str(head_d)]
        subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    # open mouth from the source art (existing stage)
    om = stage_root / "open_mouth.png"
    subprocess.run([PY, str(SCRIPTS / "make_open_mouth.py"), "--art", str(char / "rgba.png"),
                    "--layers", str(full_d), "--out", str(om)],
                   capture_output=True, text=True, timeout=900)
    # Forge rig (same invocation as studio.cmd_rig)
    forge = LAB / "forge-src" / "live2d-forge.exe"
    k2d = stage_root / f"{cid}.k2d"
    cmd = [str(forge), "run", str(char / "rgba.png"), "-o", str(k2d),
           "--backend", "seethrough", "--skip-prep",
           "--seethrough-dir", str(full_d), "--work-dir", str(stage_root / "forge_work"),
           "--vlm", "off"]
    if head_d.exists():
        cmd += ["--seethrough-head-dir", str(head_d)]
    if om.exists():
        cmd += ["--open-mouth", str(om)]
    r = subprocess.run(cmd, cwd=str(LAB / "forge-src"), capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        psd = stage_root / "forge_work" / f"{cid}.psd"
        if psd.exists():
            subprocess.run([str(forge), "build", str(psd), "-o", str(k2d),
                            "--orig", str(char / "rgba.png"), "--quality", "94"],
                           cwd=str(LAB / "forge-src"), capture_output=True, text=True, timeout=1800)
    if not k2d.exists():
        raise RuntimeError(f"staging rig failed rc={r.returncode}: {(r.stderr or r.stdout)[-500:]}")
    subprocess.run([PY, str(SCRIPTS / "k2d_bundle.py"), str(k2d), "--fix-mouth"],
                   capture_output=True, text=True, timeout=300)
    bundle_patch(k2d, stage_root, cid, char / "rgba.png")
    return k2d


# ---------------------------------------------------------------- promotion
def promote(cid: str, winners: dict, stage_root: Path, stamp: str) -> dict:
    char = OUT / cid
    backed = []
    for key, info in winners.items():
        if info["winner"] == "as-is":
            continue
        label, name = key.split("/", 1)
        target = char / label / cid / name
        if not target.exists():
            continue
        bak = target.with_name(f"{name}.pre_hybrid_{stamp}")
        shutil.copy2(target, bak)
        backed.append(str(bak))
    k2d = char / f"{cid}.k2d"
    k2d_bak = None
    if k2d.exists():
        k2d_bak = k2d.with_name(f"{cid}.k2d.pre_hybrid_{stamp}")
        shutil.copy2(k2d, k2d_bak)
    # copy winners in place, then re-rig through the existing studio path
    for key, info in winners.items():
        if info["winner"] == "as-is":
            continue
        label, name = key.split("/", 1)
        staged = stage_root / label / cid / name
        target = char / label / cid / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if staged.exists():
            shutil.copy2(staged, target)
    # the rig needs the open-mouth guide when the decomposition painted a mouth;
    # generate it here if the staging step could not, else rig without it
    om = char / "open_mouth.png"
    rig_flags = ["--no-cache"]
    if not om.exists():
        subprocess.run([PY, str(SCRIPTS / "studio.py"), "open-mouth", cid],
                       cwd=str(LAB), capture_output=True, text=True, timeout=900)
    if not om.exists():
        rig_flags.append("--no-open-mouth")
    r = subprocess.run([PY, str(SCRIPTS / "studio.py"), "rig", cid, *rig_flags],
                       cwd=str(LAB), capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"promotion rig failed: {(r.stderr or r.stdout)[-600:]}")
    # studio rig rebuilds the bundle textures; re-apply the audit-driven
    # bundle-source patch so the promoted rig matches the gated staging rig,
    # then register the patched bundle with the stage.
    patch_info = bundle_patch(k2d, char, cid, char / "rgba.png")
    # the patch changes the bundle bytes after studio rig recorded its sha;
    # resync the manifest so baselines/metrics reference the shipped bundle
    try:
        mp = STUDIO / cid / "character.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.setdefault("rig", {})["sha256"] = sha10(k2d)
        m["rig"]["bundle_patched"] = patch_info.get("patched", [])
        m.setdefault("history", []).append(
            {"stage": "hybrid_bundle_patch", "when": time.strftime("%Y-%m-%d %H:%M:%S"),
             "patched": patch_info.get("patched", []), "kept": patch_info.get("kept")})
        mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"[hybrid] manifest sha resync skipped: {exc}", flush=True)
    subprocess.run([PY, str(SCRIPTS / "studio.py"), "register", cid],
                   cwd=str(LAB), capture_output=True, text=True, timeout=600)
    return {"backed_up_layers": backed, "k2d_backup": str(k2d_bak) if k2d_bak else None,
            "bundle_patch": {"patched": patch_info.get("patched"),
                             "kept": patch_info.get("kept")}}


def redecompose_plan() -> dict:
    """ALONSO-only decompose decision via studio's policy (never the RX 6700 XT)."""
    try:
        import studio as st
        dec = st.choose_device("auto", st.decompose_job("balanced"))
        return {"device": dec.get("device"), "node": dec.get("node"),
                "reason": dec.get("reason"),
                "rejected": [f"{c.get('node')}/{c.get('name')}: {c.get('policy')}"
                             for c in dec.get("rejected") or []]}
    except Exception as exc:
        return {"device": None, "reason": f"device policy unavailable: {exc}", "rejected": []}


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--stage", action="store_true", help="also build a staging rig and gate it")
    ap.add_argument("--apply", action="store_true", help="promote winners in place if the gate passes")
    ap.add_argument("--candidate-char", action="append", default=[],
                    help="extra character id whose layers (e.g. an ALONSO legacy clone) join candidacy")
    ap.add_argument("--gpu-refine", action="store_true")
    ap.add_argument("--polish", action="store_true",
                    help="add local component-polish candidates")
    ap.add_argument("--provider", default="mock", choices=["mock", "alonso", "comfyui"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    cid = a.id
    char = OUT / cid
    if not (char / "rgba.png").exists():
        print(f"[hybrid] missing {char}/rgba.png")
        return 2
    doc = vr.load_baselines()
    floors = doc.get("floors")
    base = (doc.get("characters") or {}).get(cid)
    current = None
    if (char / f"{cid}.k2d").exists():
        current = bundle_metrics(char / f"{cid}.k2d", char / "rgba.png")

    # asset-cache: key over source + every original layer + engine version
    inputs = {"rgba.png": char / "rgba.png"}
    for label in ("full", "head"):
        d = char / label / cid
        if d.exists():
            for p in color_layers(d):
                inputs[f"{label}/{p.name}"] = p
    for xc in a.candidate_char:
        xd = OUT / xc / "full" / xc
        if xd.exists():
            for p in color_layers(xd):
                inputs[f"cand:{xc}/{p.name}"] = p
    key = ac.cache_key(inputs, {"stage": "hybrid", "engine": ENGINE_VERSION,
                                "gpu_refine": bool(a.gpu_refine), "provider": a.provider,
                                "polish": bool(a.polish),
                                "candidates": a.candidate_char})
    cache_hit = False
    winners = None
    staging = Path(a.out_dir) if a.out_dir else (char / "hybrid" / f"stage_{time.strftime('%Y%m%d_%H%M%S')}")
    if staging.exists():
        shutil.rmtree(staging)
    if ac.get(CACHE_ROOT, key, staging / "_cache"):
        rep_p = staging / "_cache" / "hybrid_report.json"
        lay_p = staging / "_cache" / "layers"
        if rep_p.exists() and lay_p.exists():
            full_rep = json.loads(rep_p.read_text(encoding="utf-8"))
            winners = full_rep["components"]
            cache_hit = True
            for kk, info in winners.items():
                for tech, fp in list(info.get("files", {}).items()):
                    cached = lay_p / Path(kk) / (Path(fp).name)
                    if cached.exists():
                        info["files"][tech] = str(cached)
            print(f"[hybrid] cache hit {key[:12]} - reusing scored assembly", flush=True)

    if winners is None:
        winners = build_candidates(cid, a.candidate_char, a.gpu_refine, a.provider,
                                   polish=a.polish)

    changed = {k: v for k, v in winners.items() if v["winner"] != "as-is"}
    print(f"[hybrid] {cid}: {len(winners)} components scored, "
          f"{len(changed)} would change:")
    for k in sorted(changed):
        v = changed[k]
        print(f"  {k:28s} as-is={v['as_is_score']} -> {v['winner']} "
              f"({v['winner_score']}) empty_as_is={v['empty_as_is']}")

    report = {"schema": "knight_hybrid/1", "id": cid, "engine": ENGINE_VERSION,
             "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "cache_key": key,
             "cache_hit": cache_hit, "current": current,
             "floors": floors, "baseline_status": (base or {}).get("status"),
             "device_plan": redecompose_plan(),
             "components": winners, "changed": sorted(changed)}
    out_dir = Path(a.out_dir) if a.out_dir else (char / "hybrid")
    out_dir.mkdir(parents=True, exist_ok=True)

    gate_problems, staged_metrics, promoted = None, None, None
    if a.stage or a.apply:
        if cache_hit and (staging / "_cache" / "layers").exists():
            # materialise a stage tree from the cached layers
            for label in ("full", "head"):
                src_dir = char / label / cid
                if not src_dir.exists():
                    continue
                dst_dir = staging / label / cid
                dst_dir.mkdir(parents=True, exist_ok=True)
                for p in sorted(src_dir.iterdir()):
                    if p.is_file():
                        shutil.copy2(p, dst_dir / p.name)
                for kk, info in winners.items():
                    lab_, name = kk.split("/", 1)
                    if lab_ == label and info["winner"] != "as-is":
                        sf = Path(info["files"][info["winner"]])
                        if sf.exists():
                            shutil.copy2(sf, dst_dir / name)
            # rig from the materialised tree (same path as a fresh staging rig)
            staged_root = staging
            # reuse stage_rig by pointing it at a fresh root is wasteful; rig inline:
            k2d = _rig_tree(cid, staged_root)
        else:
            k2d = stage_rig(cid, winners, staging)
        staged_metrics = bundle_metrics(k2d, char / "rgba.png")
        # gate: floors always; regression vs an *accepted* baseline only;
        # plus the bundle-model audit (waist split, contour, strand purity)
        eff_base = base if (base and base.get("status") != "defective") else None
        gate_problems = vr.compare(staged_metrics, eff_base, floors=floors)
        audit = audit_bundle(k2d, staging, cid)
        report["bundle_audit"] = audit
        gate_problems += [f"AUDIT: {d}" for d in audit["defects"]]
        # must actually improve the targeted defect (or IoU) vs current
        improved = False
        if current:
            improved = (staged_metrics["iou"] > current["iou"] + 0.005
                        or staged_metrics["regions"]["face"]["mae"] < current["regions"]["face"]["mae"] - 1.0
                        or staged_metrics["regions"]["legs"]["coverage"] > current["regions"]["legs"]["coverage"] + 0.01)
            # occlusion/contamination repairs are invisible to rest metrics
            # (hidden pixels) but are production defects: count them
            cur_audit = audit_bundle(char / f"{cid}.k2d", char, cid)
            report["current_audit"] = cur_audit
            contam_winners = sum(1 for v in winners.values()
                                 if v["winner"] == "occlusion-recolor"
                                 and v.get("contamination", 0) >= 0.08)
            if len(audit["defects"]) < len(cur_audit["defects"]):
                improved = True
            elif contam_winners and not audit["defects"]:
                improved = True
        else:
            improved = True
        report.update({"staged_metrics": staged_metrics, "gate_problems": gate_problems,
                       "improved": improved, "staged_k2d": str(k2d)})
        print(f"[hybrid] staged iou={staged_metrics['iou']:.4f} "
              f"face(mae={staged_metrics['regions']['face']['mae']:.1f} "
              f"cov={staged_metrics['regions']['face']['coverage']:.3f}) "
              f"legs(cov={staged_metrics['regions']['legs']['coverage']:.3f}) "
              f"improved={improved} gate={gate_problems or 'PASS'}", flush=True)
        if not cache_hit:
            payload = staging / "_cache_payload"
            payload.mkdir(parents=True, exist_ok=True)
            for kk, info in winners.items():
                for tech, fp in info.get("files", {}).items():
                    target = payload / "layers" / kk / Path(fp).name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if Path(fp).exists():
                        shutil.copy2(fp, target)
            (payload / "hybrid_report.json").write_text(
                json.dumps({"components": winners}, indent=2, ensure_ascii=False), encoding="utf-8")
            try:
                ac.put(CACHE_ROOT, key, payload)
            except (FileExistsError, OSError, ValueError) as exc:
                print(f"[hybrid] cache store skipped: {exc}", flush=True)
            shutil.rmtree(payload, ignore_errors=True)
        if a.apply:
            if gate_problems:
                print("[hybrid] GATE FAILED - promotion refused; current character untouched", flush=True)
            elif not improved:
                print("[hybrid] no measured improvement - promotion refused", flush=True)
            else:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                promoted = promote(cid, winners, staging, stamp)
                after = bundle_metrics(char / f"{cid}.k2d", char / "rgba.png")
                report.update({"promoted": promoted, "after_metrics": after})
                print(f"[hybrid] PROMOTED: {len(changed)} components; after iou={after['iou']:.4f} "
                      f"face mae={after['regions']['face']['mae']:.1f} "
                      f"legs cov={after['regions']['legs']['coverage']:.3f}", flush=True)
                # guarded baseline accept (refuses defective/floor-failing candidates)
                ok, reasons = vr.can_accept(after, base, floors)
                if ok:
                    doc.setdefault("characters", {})[cid] = {**after,
                        "k2d_sha": sha10(char / f"{cid}.k2d"), "status": "accepted",
                        "note": f"hybrid engine {ENGINE_VERSION} ({cid} promoted components)"}
                    vr.save_baselines(doc)
                    print("[hybrid] baseline accepted (floors pass, no regression)", flush=True)
                else:
                    print(f"[hybrid] baseline NOT accepted: {reasons}", flush=True)
    rep_path = out_dir / f"hybrid_report_{cid}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[hybrid] report -> {rep_path}")
    if a.json:
        print(json.dumps({k: report[k] for k in ("id", "changed", "current", "staged_metrics", "gate_problems", "improved") if k in report}, indent=2, ensure_ascii=False))
    if gate_problems:
        return 1
    return 0


def _rig_tree(cid: str, root: Path) -> Path:
    """Rig a pre-materialised staging tree (cache-hit path)."""
    char = OUT / cid
    full_d, head_d = root / "full" / cid, root / "head" / cid
    for script in ("repair_layers.py", "clip_layers_to_source.py"):
        cmd = [PY, str(SCRIPTS / script), "--source", str(char / "rgba.png"), "--full", str(full_d)]
        if head_d.exists():
            cmd += ["--head", str(head_d)]
        subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    om = root / "open_mouth.png"
    if not om.exists():
        subprocess.run([PY, str(SCRIPTS / "make_open_mouth.py"), "--art", str(char / "rgba.png"),
                        "--layers", str(full_d), "--out", str(om)],
                       capture_output=True, text=True, timeout=900)
    forge = LAB / "forge-src" / "live2d-forge.exe"
    k2d = root / f"{cid}.k2d"
    cmd = [str(forge), "run", str(char / "rgba.png"), "-o", str(k2d), "--backend", "seethrough",
           "--skip-prep", "--seethrough-dir", str(full_d),
           "--work-dir", str(root / "forge_work"), "--vlm", "off"]
    if head_d.exists():
        cmd += ["--seethrough-head-dir", str(head_d)]
    if om.exists():
        cmd += ["--open-mouth", str(om)]
    r = subprocess.run(cmd, cwd=str(LAB / "forge-src"), capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        psd = root / "forge_work" / f"{cid}.psd"
        if psd.exists():
            subprocess.run([str(forge), "build", str(psd), "-o", str(k2d), "--orig",
                            str(char / "rgba.png"), "--quality", "94"],
                           cwd=str(LAB / "forge-src"), capture_output=True, text=True, timeout=1800)
    if not k2d.exists():
        raise RuntimeError(f"cache-hit rig failed: {(r.stderr or r.stdout)[-500:]}")
    subprocess.run([PY, str(SCRIPTS / "k2d_bundle.py"), str(k2d), "--fix-mouth"],
                   capture_output=True, text=True, timeout=300)
    bundle_patch(k2d, root, cid, char / "rgba.png")
    return k2d


if __name__ == "__main__":
    raise SystemExit(main())
