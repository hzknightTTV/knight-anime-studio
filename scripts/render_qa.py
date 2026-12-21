"""Render-level QA for a rigged character: what the stage actually draws.

Composites the .k2d bundle (scripts/render_k2d.py) and compares it against the
source RGBA artwork, then checks the layer metadata that the numerical asset
tests do not cover:

  silhouette   bbox-normalized IoU of render vs source
  body regions per-band coverage (head / torso / arms / legs) - a missing
               thigh or dropped limb shows up as a region hole
  limbs        connected components of the render silhouette that do not touch
               the main body (disconnected limbs)
  proportions  correlation of the width profile (row occupancy) render vs source
  features     eye/mouth/face layer boxes: eyes above mouth, eyes symmetric
               about the face centre, mouth centred under the eyes
  alignment    every drawn layer's opaque box must lie inside the source
               silhouette (dilated) - a misplaced layer leaves the body

Usage:
  python scripts/render_qa.py --id knight_operator_v4 [--json-out qa.json] [--sheet qa.png]

Exit code 1 on FAIL. CPU only; no stage required.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"

REGION_BANDS = {"head": (0.00, 0.22), "torso": (0.22, 0.55),
                "arms": (0.22, 0.62), "legs": (0.55, 1.00)}
# Thresholds are calibrated on the production V4 art (hair-heavy anime): the
# rig legitimately drops thin hair wisps, so the bar catches gross defects
# (a missing limb or body region) rather than style-level differences.
COVERAGE_MIN = 0.78    # fraction of source px covered in a band
IOU_MIN = 0.85
PROFILE_CORR_MIN = 0.985
CENTER_TOL = 0.12      # face-relative


def mask_of(a: np.ndarray) -> np.ndarray:
    return a[:, :, 3] > 30


def bbox(m: np.ndarray):
    ys, xs = np.where(m)
    if len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def normalize(m: np.ndarray, size=(512, 512)):
    """Aspect-preserving fit of the mask bbox into a square canvas.

    Stretching a tall character bbox to a square (the old behaviour) distorts
    source and render by different factors whenever their bbox aspects differ,
    which crushed Claymore's IoU to 0.30 despite a visually correct rig.
    """
    b = bbox(m)
    crop = Image.fromarray(m.astype(np.uint8) * 255).crop(b)
    scale = min(size[0] / max(1, crop.size[0]), size[1] / max(1, crop.size[1]))
    nw, nh = max(1, round(crop.size[0] * scale)), max(1, round(crop.size[1] * scale))
    resized = crop.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("L", size, 0)
    canvas.paste(resized, ((size[0] - nw) // 2, (size[1] - nh) // 2))
    return np.asarray(canvas) > 127


def main_component(m: np.ndarray) -> np.ndarray:
    """Largest connected component only.

    Silhouette metrics must describe the character, not stray specks: a single
    detached blob (e.g. a misplaced layer) otherwise expands the bbox and
    poisons IoU/coverage. Detached components are still reported separately
    from the full mask.
    """
    if not m.any():
        return m
    import cv2
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 2:
        return m
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lbl == main


def profile(m: np.ndarray, rows: int = 64) -> np.ndarray:
    b = bbox(m)
    mm = m[b[1]:b[3], b[0]:b[2]]
    h = mm.shape[0]
    return np.array([mm[min(h - 1, int((i + 0.5) * h / rows))].sum() / max(1, mm.shape[1])
                     for i in range(rows)])


def region_coverage(src: np.ndarray, ren: np.ndarray) -> dict:
    """Per band: source px that the render covers (after bbox alignment)."""
    sb, rb = bbox(src), bbox(ren)
    sh, rh = sb[3] - sb[1], rb[3] - rb[1]
    out = {}
    for name, (f0, f1) in REGION_BANDS.items():
        s = src[sb[1] + int(f0 * sh): sb[1] + int(f1 * sh), sb[0]:sb[2]]
        r = ren[rb[1] + int(f0 * rh): rb[1] + int(f1 * rh), rb[0]:rb[2]]
        if s.sum() == 0:
            out[name] = {"source_px": 0, "covered": None}
            continue
        rr = np.asarray(Image.fromarray(r.astype(np.uint8) * 255).resize(
            (s.shape[1], s.shape[0]), Image.Resampling.BILINEAR)) > 127
        out[name] = {"source_px": int(s.sum()), "covered": round(float((s & rr).sum() / s.sum()), 3)}
    return out


def components(m: np.ndarray, min_frac: float = 0.004) -> list:
    """Significant connected components that are not the main body."""
    try:
        from scipy import ndimage
        lbl, n = ndimage.label(m)
        sizes = ndimage.sum(m, lbl, range(1, n + 1))
        labels = [(i + 1, float(sizes[i])) for i in range(n)]
    except ImportError:
        import cv2
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        labels = [(i, float(stats[i, cv2.CC_STAT_AREA])) for i in range(1, n)]
    keep = [(i, s) for i, s in labels if s >= m.sum() * min_frac]
    if not keep:
        return []
    main = max(keep, key=lambda t: t[1])[0]
    detached = []
    for i, s in keep:
        if i == main:
            continue
        ys, xs = np.where(lbl == i)
        detached.append({"area": int(s), "bbox": [int(xs.min()), int(ys.min()),
                                                  int(xs.max()), int(ys.max())]})
    return detached


def feature_checks(model: dict) -> dict:
    # Only layers the stage actually draws count; the mouth is driven by curves
    # at runtime, so fall back to the rig's mouth curve when its layers rest hidden.
    L = {l["name"]: l for l in model["layers"] if not l.get("hidden")}
    face = L.get("輪郭ベース")
    eyes = [L.get("白目R"), L.get("白目L")]
    mouth = next((v for k, v in L.items() if k.startswith("口P2L") and v.get("w")), None)
    curve_mouth = (model.get("curves") or {}).get("mouth") or {}
    out = {"ok": True, "reasons": []}
    if not face:
        out.update(ok=False, reasons=["no face layer"])
        return out
    fx = face["x"] + face["w"] / 2
    fy = face["y"] + face["h"] / 2
    if any(e is None for e in eyes):
        out["reasons"].append("missing eye layer")
    else:
        ex = [e["x"] + e["w"] / 2 for e in eyes]
        ey = [e["y"] + e["h"] / 2 for e in eyes]
        out["eye_center"] = [round(sum(ex) / 2, 1), round(sum(ey) / 2, 1)]
        out["face_center"] = [round(fx, 1), round(fy, 1)]
        if abs((ex[0] + ex[1]) / 2 - fx) > face["w"] * CENTER_TOL:
            out["reasons"].append(f"eyes off face centre x ({(ex[0]+ex[1])/2:.0f} vs {fx:.0f})")
        if abs(ey[0] - ey[1]) > face["h"] * 0.05:
            out["reasons"].append(f"eye rows differ ({ey[0]:.0f} vs {ey[1]:.0f})")
    if mouth is not None:
        mx = mouth["x"] + mouth["w"] / 2
        my = mouth["y"] + mouth["h"] / 2
    elif curve_mouth.get("xa") is not None and curve_mouth.get("Y"):
        mx = (float(curve_mouth["xa"]) + float(curve_mouth["xb"])) / 2
        my = float(np.mean(curve_mouth["Y"]))
    else:
        mx = my = None
        out["reasons"].append("missing mouth layer and mouth curve")
    if mx is not None:
        out["mouth_center"] = [round(mx, 1), round(my, 1)]
        if abs(mx - fx) > face["w"] * CENTER_TOL:
            out["reasons"].append(f"mouth off face centre x ({mx:.0f} vs {fx:.0f})")
        if any(my <= e["y"] + e["h"] / 2 for e in eyes if e):
            out["reasons"].append("mouth is not below the eyes")
    out["ok"] = not out["reasons"]
    return out


def layer_alignment(model: dict, payload: bytes, src: np.ndarray,
                    ren: np.ndarray | None = None) -> dict:
    """Each drawn layer's opaque pixels must sit inside the source silhouette.

    Render-space mapping (fixed 2026-12-21): bundle canvas coordinates are
    mapped into source space by the affine transform between the render's
    main-component bbox and the source's silhouette bbox - NOT by scaling
    from the canvas origin, which is wrong whenever either canvas pads the
    character asymmetrically (2048 bundle vs 1024 source). The metric is the
    fraction of the layer's own mapped pixels inside the dilated silhouette,
    not the fill ratio of its bounding box (boxes legitimately contain
    background between limbs/strands).
    """
    import io
    import cv2
    sm = main_component(mask_of(src))
    sb = bbox(sm)
    if ren is not None:
        rb = bbox(main_component(mask_of(ren)))
    else:
        rb = (0, 0, model["size"][0], model["size"][1])
    if sb is None or rb is None:
        return {}
    H, W = sm.shape
    sx = (sb[2] - sb[0]) / max(1, rb[2] - rb[0])
    sy = (sb[3] - sb[1]) / max(1, rb[3] - rb[1])
    allowed = cv2.dilate(sm.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    outside = {}
    for L in model["layers"]:
        if L.get("hidden") or not L.get("len"):
            continue
        try:
            a = np.asarray(Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA"))
        except Exception:  # noqa: BLE001
            continue
        m = a[:, :, 3] > 30
        npx = int(m.sum())
        if npx < 50:
            continue
        ys, xs = np.where(m)
        if npx > 20000:  # subsample large layers; the fraction is what matters
            sel = np.linspace(0, npx - 1, 20000).astype(int)
            ys, xs = ys[sel], xs[sel]
        gx = sb[0] + (L["x"] + xs - rb[0]) * sx
        gy = sb[1] + (L["y"] + ys - rb[1]) * sy
        ix = np.clip(np.round(gx).astype(int), 0, W - 1)
        iy = np.clip(np.round(gy).astype(int), 0, H - 1)
        inside = float(allowed[iy, ix].mean())
        if inside < 0.85:
            outside[L["name"]] = round(1 - inside, 3)
    return outside


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--k2d", default="")
    ap.add_argument("--source", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--sheet", default="")
    a = ap.parse_args()
    d = OUT / a.id
    if a.k2d:
        k2d = Path(a.k2d)
    else:
        man = LAB / "studio" / a.id / "character.json"
        k2d = Path(json.loads(man.read_text(encoding="utf-8")).get("rig", {}).get("k2d", ""))
    src_p = Path(a.source) if a.source else d / "rgba.png"
    if not k2d.exists() or not src_p.exists():
        raise SystemExit(f"missing bundle or source: {k2d} / {src_p}")

    render = Path(a.json_out or (d / "render_qa")).with_suffix(".render.png")
    subprocess.run([sys.executable, str(SCRIPTS / "render_k2d.py"), str(k2d), "--out", str(render)],
                   check=True, capture_output=True)

    sys.path.insert(0, str(SCRIPTS))
    from k2d_bundle import read_bundle
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    src = np.asarray(Image.open(src_p).convert("RGBA"))
    ren = np.asarray(Image.open(render).convert("RGBA"))
    sm, rm = mask_of(src), mask_of(ren)
    det = components(rm)  # detached detection always sees the full mask
    sm_m, rm_m = main_component(sm), main_component(rm)
    sn, rn = normalize(sm_m), normalize(rm_m)
    iou = float((sn & rn).sum() / max(1, (sn | rn).sum()))
    cov = region_coverage(sm_m, rm_m)
    pf = float(np.corrcoef(profile(sm_m), profile(rm_m))[0, 1])
    feat = feature_checks(model)
    align = layer_alignment(model, payload, src, ren)

    fails = []
    if iou < IOU_MIN:
        fails.append(f"silhouette IoU {iou:.3f} < {IOU_MIN}")
    for name, c in cov.items():
        if c["covered"] is not None and c["covered"] < COVERAGE_MIN:
            fails.append(f"missing body region: {name} covered {c['covered']} < {COVERAGE_MIN}")
    if det:
        fails.append(f"disconnected limbs/components: {det}")
    if pf < PROFILE_CORR_MIN:
        fails.append(f"width profile correlation {pf:.4f} < {PROFILE_CORR_MIN} (proportions off)")
    if not feat["ok"]:
        fails.extend(f"facial feature: {r}" for r in feat["reasons"])
    if align:
        fails.append(f"layers outside source silhouette: {align}")

    rep = {"id": a.id, "k2d": str(k2d), "source": str(src_p),
           "silhouette_iou": round(iou, 4), "region_coverage": cov,
           "detached": det, "profile_corr": round(pf, 4),
           "features": feat, "misaligned_layers": align,
           "pass": not fails, "failures": fails}
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.sheet:
        sw = Image.open(src_p).convert("RGBA").resize((512, 512))
        rw = Image.open(render).convert("RGBA").resize((512, 512))
        sheet = Image.new("RGBA", (1024, 512), (255, 255, 255, 255))
        sheet.alpha_composite(sw, (0, 0))
        sheet.alpha_composite(rw, (512, 0))
        Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(a.sheet)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
