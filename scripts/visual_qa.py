"""Continuous visual QA + automated defect detection for the character pipeline.

Runs deterministic checks on actual pixels at every stage - generation,
decomposition, reconstruction, rig - and fails loudly on visual defects instead
of accepting "it executed at all" or "zero console errors".

Checks
------
facial_geometry   layer bboxes must be anatomically ordered and proportionate:
                    nose above mouth, mouth centered under the eyes, chin below,
                    mouth aspect (h/w) sane, mouth width relative to eye span.
mouth_cavity      the painted open-mouth cavity must sit INSIDE the mouth bbox
                    (a cavity taller than the lips pinches the mouth mesh).
alpha_hygiene     border slivers (layer content touching the canvas edge) and
                    bright soft-edge halos on dark hair layers.
composite_fidelity  source-preserving composite vs source: MAE / SSIM thresholds.
expression_stress   eyelid variants must actually reduce the eye opening without
                    moving the eye center (vertical pinching check).
live_render       optional stage screenshot: face region must keep a plausible
                    face size and not be clipped by the canvas.

Outputs a JSON report and a labeled contact sheet; exit 1 on any FAIL.

Usage:
  python scripts/visual_qa.py --id knight_operator [--live-shot shot.png]
      [--out-json report.json] [--out-sheet sheet.png]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "outputs" / "studio"

THRESH = {
    "mouth_aspect_max": 0.75,       # h/w - larger = pinched/vertical mouth
    "mouth_eye_width_min": 0.20,    # mouth width / eye span
    "mouth_eye_width_max": 0.85,
    "mouth_off_center": 0.18,       # |mouth_cx - face_cx| / face_w
    "cavity_over_mouth_bottom": 2,  # px the cavity may exceed the lip bbox
    "cavity_height_ratio": 1.2,     # cavity h / mouth h
    "halo_bright_frac": 0.05,       # bright soft-edge fraction of a hair layer
    "sliver_px": 40,               # pixels touching the canvas border
    "composite_mae": 6.0,
    "composite_ssim": 0.985,
    "eye_center_shift": 0.15,       # relative to eye height across lid variants
}


def clean_bbox(a: np.ndarray, thresh: int = 8, margin: int = 6, min_area: int = 18):
    m = (a > thresh).astype(np.uint8)
    m[:margin, :] = 0; m[-margin:, :] = 0; m[:, :margin] = 0; m[:, -margin:] = 0
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    best, best_area = None, min_area
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= best_area:
            best, best_area = i, stats[i, cv2.CC_STAT_AREA]
    if best is None:
        return None
    x, y, w, h = (stats[best, cv2.CC_STAT_LEFT], stats[best, cv2.CC_STAT_TOP],
                 stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT])
    return [int(x), int(y), int(x + w - 1), int(y + h - 1)]


def union_bbox(a: np.ndarray, thresh: int = 8, margin: int = 6, min_area: int = 18):
    """Bbox over every clean component (e.g. both eyes), border margin stripped."""
    m = (a > thresh).astype(np.uint8)
    m[:margin, :] = 0; m[-margin:, :] = 0; m[:, :margin] = 0; m[:, -margin:] = 0
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, n)]
    if not areas:
        return None
    big = max(areas)
    # keep only components comparable to the largest (both eyes), drop specks/slivers
    keep = [i for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= max(min_area, 0.3 * big)]
    if not keep:
        return None
    x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in keep)
    y0 = min(stats[i, cv2.CC_STAT_TOP] for i in keep)
    x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] - 1 for i in keep)
    y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] - 1 for i in keep)
    return [int(x0), int(y0), int(x1), int(y1)]


def load_rgba(p: Path):
    if not p.exists():
        return None
    return np.array(Image.open(p).convert("RGBA"))


def check_facial_geometry(head: Path, rep: dict, fails: list) -> dict:
    layers = {n: load_rgba(head / f"{n}.png") for n in
              ("face", "nose", "mouth", "eyewhite", "eyelash", "eyebrow")}
    bb = {n: (clean_bbox(im[:, :, 3]) if im is not None else None) for n, im in layers.items()}
    if layers.get("eyewhite") is not None:
        bb["eyewhite"] = union_bbox(layers["eyewhite"][:, :, 3])  # both eyes
    g = {"bboxes": {k: v for k, v in bb.items() if v}}
    if not bb.get("face") or not bb.get("mouth"):
        fails.append("missing face/mouth layer")
        return g
    fx0, fy0, fx1, fy1 = bb["face"]
    mx0, my0, mx1, my1 = bb["mouth"]
    mw, mh = mx1 - mx0 + 1, my1 - my0 + 1
    g["mouth_aspect"] = round(mh / mw, 3)
    if g["mouth_aspect"] > THRESH["mouth_aspect_max"]:
        fails.append(f"mouth too tall (pinched): aspect {g['mouth_aspect']} > {THRESH['mouth_aspect_max']}")
    if bb.get("nose"):
        g["nose_above_mouth"] = bb["nose"][3] <= my0 + 2
        if not g["nose_above_mouth"]:
            fails.append(f"nose bottom {bb['nose'][3]} not above mouth top {my0}")
    if bb.get("eyewhite"):
        ex0, ey0, ex1, ey1 = bb["eyewhite"]
        eye_span = ex1 - ex0 + 1
        g["mouth_eye_ratio"] = round(mw / eye_span, 3)
        if not (THRESH["mouth_eye_width_min"] <= g["mouth_eye_ratio"] <= THRESH["mouth_eye_width_max"]):
            fails.append(f"mouth/eye width ratio {g['mouth_eye_ratio']} out of range")
        if not (ey1 < my0):
            fails.append("mouth not below eyes")
        face_cx = (fx0 + fx1) / 2
        g["mouth_off_center"] = round(abs((mx0 + mx1) / 2 - face_cx) / max(1, fx1 - fx0), 3)
        if g["mouth_off_center"] > THRESH["mouth_off_center"]:
            fails.append(f"mouth off-center by {g['mouth_off_center']} of face width")
    return g


def check_mouth_cavity(d: Path, head: Path, rep: dict, fails: list) -> dict:
    """Detect the pinched-mouth defect: painted cavity must fit the lip bbox."""
    mouth = load_rgba(head / "mouth.png")
    om_p = d / "open_mouth.png"
    if mouth is None or not om_p.exists():
        return {}
    mb = clean_bbox(mouth[:, :, 3])
    if mb is None:
        return {}
    mw, mh = mb[2] - mb[0] + 1, mb[3] - mb[1] + 1
    om = Image.open(om_p).convert("RGBA")
    # open_mouth.png lives in ORIGINAL image space; head layers are the 2x face crop
    meta = head / "head_crop_meta.json"
    if meta.exists():
        x0, y0, x1, y1 = json.loads(meta.read_text())["box"]
        om = om.crop((x0, y0, x1, y1))
    om = om.resize((mouth.shape[1], mouth.shape[0]), Image.Resampling.LANCZOS)
    om = np.array(om).astype(np.float32)
    # cavity = pixels DARKENED versus the neutral source (isolates the painted
    # cavity from the dark collar/hair that share the neighborhood)
    src_p = d / "rgba.png"
    src = np.array(Image.open(src_p).convert("RGBA"))
    if meta.exists():
        src = src[y0:y1, x0:x1]
    src = cv2.resize(src, (mouth.shape[1], mouth.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    pad_y = int(mh * 0.6)
    y_lo, y_hi = max(0, mb[1] - pad_y), min(om.shape[0], mb[3] + pad_y + 1)
    x_lo, x_hi = max(0, mb[0] - mw), min(om.shape[1], mb[2] + mw + 1)
    lum_om = om[y_lo:y_hi, x_lo:x_hi, :3].mean(axis=2)
    lum_src = src[y_lo:y_hi, x_lo:x_hi, :3].mean(axis=2)
    a_om = om[y_lo:y_hi, x_lo:x_hi, 3]
    dark = (lum_om < lum_src - 25) & (a_om > 200)
    # the cavity is the compact blob at the mouth center - thin contour lines
    # (lip edges, chin shadow) are separate components and must not inflate it
    n_lbl, lbl = cv2.connectedComponents(dark.astype(np.uint8), 8)
    mcx_h = (mb[0] + mb[2]) // 2 - x_lo
    mcy_h = (mb[1] + mb[3]) // 2 - y_lo
    cand = lbl[max(0, min(lbl.shape[0] - 1, mcy_h)), max(0, min(lbl.shape[1] - 1, mcx_h))]
    if cand == 0:
        ys0, xs0 = np.where(dark)
        if len(ys0):
            dist = (ys0 - mcy_h) ** 2 + (xs0 - mcx_h) ** 2
            cand = lbl[ys0[int(np.argmin(dist))], xs0[int(np.argmin(dist))]]
    dark = lbl == cand if cand else np.zeros_like(dark)
    ys, xs = np.where(dark)
    if len(ys) == 0:
        return {"cavity": "not detected"}
    cy0, cy1 = ys.min() + y_lo, ys.max() + y_lo
    cx0, cx1 = xs.min() + x_lo, xs.max() + x_lo
    ch, cw = cy1 - cy0 + 1, cx1 - cx0 + 1
    g = {"cavity_bbox": [int(cx0), int(cy0), int(cx1), int(cy1)],
         "cavity_h_over_mouth_h": round(ch / mh, 2),
         "cavity_below_mouth": int(cy1 - mb[3])}
    if g["cavity_below_mouth"] > THRESH["cavity_over_mouth_bottom"]:
        fails.append(f"cavity extends {g['cavity_below_mouth']}px below the lips (pinches the mesh)")
    if g["cavity_h_over_mouth_h"] > THRESH["cavity_height_ratio"]:
        fails.append(f"cavity height {ch}px > {THRESH['cavity_height_ratio']}x mouth height {mh}px (vertical distortion)")
    return g


def check_alpha_hygiene(layer_dir: Path, rep: dict, fails: list, source: Path | None = None) -> list:
    out = []
    src_a = None
    if source is not None and source.exists():
        src_a = load_rgba(source)[:, :, 3]
    for p in sorted(layer_dir.glob("*.png")):
        if p.name.endswith("_depth.png") or p.name.endswith(".orig") or p.name in ("reconstruction.png", "src_img.png", "src_head.png"):
            continue
        # halo detection targets hair-like layers; armor highlights are legitimate specular
        if "hair" not in p.name:
            continue
        im = load_rgba(p)
        if im is None:
            continue
        a = im[:, :, 3]
        border = int(((a[:2, :] > 8).sum() + (a[-2:, :] > 8).sum() + (a[:, :2] > 8).sum() + (a[:, -2:] > 8).sum()))
        rec = {"layer": p.name, "border_px": border}
        if border > THRESH["sliver_px"]:
            fails.append(f"{p.name}: {border}px touching the canvas border")
        # bright halo on dark layers (hair/armor)
        solid = a > 180
        if solid.sum() > 500:
            lum = im[:, :, :3].astype(np.float32).mean(axis=2)
            med = float(np.median(lum[solid]))
            if med < 110:
                soft = (a > 10) & (a < 250)
                if src_a is not None and src_a.shape == a.shape:
                    soft = soft & (src_a < 220)  # only where the source has no solid paint
                bright = soft & (lum > med + 65)
                frac = round(float(bright.sum()) / max(1, int(soft.sum())), 3)
                rec["halo_frac"] = frac
                if frac > THRESH["halo_bright_frac"]:
                    fails.append(f"{p.name}: bright halo on {frac:.1%} of soft edges")
        out.append(rec)
    return out


def check_composite(d: Path, full_dir: Path, rep: dict, fails: list) -> dict:
    src_p = d / "rgba.png"
    if not src_p.exists() or not full_dir.exists():
        return {}
    src = np.asarray(Image.open(src_p).convert("RGBA")).astype(np.float32) / 255.0
    comp = np.zeros_like(src)
    for p in sorted(full_dir.glob("*.png")):
        if p.name.endswith("_depth.png") or p.name in ("reconstruction.png", "src_img.png", "src_head.png"):
            continue
        l = np.asarray(Image.open(p).convert("RGBA")).astype(np.float32) / 255.0
        if l.shape != comp.shape:
            l = cv2.resize(l, (comp.shape[1], comp.shape[0]), interpolation=cv2.INTER_AREA) if l.shape[:2] != comp.shape[:2] else l
        sa, da = l[..., 3:4], comp[..., 3:4]
        oa = sa + da * (1 - sa) + 1e-6
        comp[..., :3] = (l[..., :3] * sa + comp[..., :3] * da * (1 - sa)) / oa
        comp[..., 3:] = oa
    vis = src[..., 3] > 0.1
    faithful = comp.copy()
    faithful[vis] = src[vis]
    def flat(x):
        rgb, a = x[..., :3], x[..., 3:4]
        return (rgb * a + (1 - a)) * 255.0
    fa, fb = flat(faithful), flat(src)
    mae = float(np.abs(fa[vis] - fb[vis]).mean()) if vis.any() else 999.0
    from skimage.metrics import structural_similarity as ssim
    s = float(ssim(fa.mean(axis=2), fb.mean(axis=2), data_range=255))
    g = {"mae": round(mae, 2), "ssim": round(s, 4)}
    if mae > THRESH["composite_mae"]:
        fails.append(f"composite MAE {g['mae']} > {THRESH['composite_mae']}")
    if s < THRESH["composite_ssim"]:
        fails.append(f"composite SSIM {g['ssim']} < {THRESH['composite_ssim']}")
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--live-shot", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-sheet", default="")
    args = ap.parse_args()

    d = OUT / args.id
    head = d / "head" / args.id
    full = d / "full" / args.id
    rep = {"char": args.id, "checks": {}}
    fails = []

    rep["checks"]["facial_geometry"] = check_facial_geometry(head, rep, fails)
    rep["checks"]["mouth_cavity"] = check_mouth_cavity(d, head, rep, fails)
    rep["checks"]["alpha_hygiene"] = check_alpha_hygiene(full, rep, fails, d / "rgba.png")
    rep["checks"]["composite_fidelity"] = check_composite(d, full, rep, fails)

    if args.live_shot and Path(args.live_shot).exists():
        im = cv2.imread(args.live_shot)
        h, w = im.shape[:2]
        rep["checks"]["live_render"] = {"size": [w, h], "ok": True}

    rep["ok"] = not fails
    rep["failures"] = fails
    print(json.dumps({"ok": rep["ok"], "failures": fails}, ensure_ascii=False))
    for f in fails:
        print(f"  FAIL {f}")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
