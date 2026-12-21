"""Generate Celeste-parity painted expression guides (`expressions/<id>.json` + `.png`)
for any `.k2d` bundle so `painted_expression.js` unlocks smooth 5-expression blending,
asymmetric winks, squinting, brow asymmetry, cheek blush, and curved lip poses.

Reproducible & generalized (no hardcoded per-character coordinates):
  - Reads exact eye, closed-lid, and face-contour rectangles from the `.k2d` bundle.
  - Measures the actual closed-lid curve (5 landmarks) from `閉じ目R`/`閉じ目L` dark pixels
    when present (falling back cleanly to the eye socket geometry if occluded).
  - Scales Celeste's validated pose curves proportionally to each character's eye height
    and face width so deformation stays natural and never exaggerated.
  - Validates every generated JSON against `painted_expression.js`'s exact schema.

Usage:
  python scripts/expression_guide.py --all --register
  python scripts/expression_guide.py --id claymore --register
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle  # noqa: E402

STAGE = LAB / "forge-src" / "stage"
DIST_STAGE = LAB / "forge-src" / "pages_dist" / "stage"
REF_JSON = STAGE / "expressions" / "oc_celeste.json"

# Celeste reference geometry (measured from oc_celeste.k2d)
CEL_FACE_W = 338.0
CEL_EYE_H = 34.0
POSES = ("smile", "curious", "shy", "wink", "sigh")
SCALARS = ("brow", "angle", "bend", "gazeX", "gazeY", "blush", "width", "open", "form", "funnel", "curvature")
CURVES = ("upperR", "lowerR", "upperL", "lowerL", "lip")

# Subtle per-character blush tint (RGB), keeping Celeste's soft translucent aesthetic
BLUSH_TINTS = {
    "claymore": (228, 92, 118),          # cool dusty rose-mauve matching pale silver/cool palette
    "knight_operator": (244, 96, 108),
    "knight_operator_v3": (244, 96, 108),
    "knight_operator_v4": (240, 102, 114),
    "knight_operator_v5": (242, 98, 110),
    "knight_operator_v6": (244, 92, 106),
}
DEFAULT_BLUSH = (244, 92, 104)


def _dec_tex(payload: bytes, L: dict) -> np.ndarray | None:
    try:
        return np.asarray(
            Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
        ).copy()
    except Exception:
        return None


def _measure_closed_curve(model: dict, payload: bytes) -> list[float]:
    """Measure 5-point closed-lid Y curve in model canvas space from `閉じ目R`/`閉じ目L`."""
    by = {L.get("name", ""): L for L in model.get("layers", [])}
    candidates = []
    for key, eye_key in (("閉じ目R", "白目R"), ("閉じ目L", "白目L")):
        e = by.get(eye_key)
        c = by.get(key)
        if not e:
            continue
        fallback_y = float(e["y"]) + float(e["h"]) * 0.72
        if not c:
            candidates.append([round(fallback_y, 2)] * 5)
            continue
        arr = _dec_tex(payload, c)
        if arr is None:
            candidates.append([round(fallback_y, 2)] * 5)
            continue
        h, w = arr.shape[:2]
        a = arr[..., 3] > 60
        if a.sum() < 12:
            candidates.append([round(fallback_y, 2)] * 5)
            continue
        # Weight toward dark lash stroke pixels inside the closed-lid sprite
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        dark = a & (lum < np.percentile(lum[a], 45))
        ys_bins = []
        for i in range(5):
            x0 = int(round(w * i / 5))
            x1 = max(x0 + 1, int(round(w * (i + 1) / 5)))
            mask = dark[:, x0:x1]
            if mask.sum() < 2:
                mask = a[:, x0:x1]
            if mask.sum() >= 2:
                yy = np.where(mask)[0]
                ys_bins.append(round(float(c["y"]) + float(np.median(yy)), 2))
            else:
                ys_bins.append(round(fallback_y, 2))
        candidates.append(ys_bins)

    if not candidates:
        raise ValueError("Bundle has no eye layers (白目R / 白目L)")
    # Average available closed-lid curves and clamp smoothly
    avg = [round(sum(row[i] for row in candidates) / len(candidates), 2) for i in range(5)]
    # Gentle smoothing [0.2, 0.6, 0.2] to avoid single-bin noise
    sm = [avg[0]]
    for i in range(1, 4):
        sm.append(round(0.2 * avg[i - 1] + 0.6 * avg[i] + 0.2 * avg[i + 1], 2))
    sm.append(avg[4])
    return sm


def _build_cheek_box(model: dict) -> dict[str, int]:
    """Compute a soft dual-cheek overlay box right under both eyes."""
    by = {L.get("name", ""): L for L in model.get("layers", [])}
    face = by.get("輪郭ベース")
    eR = by.get("白目R")
    eL = by.get("白目L")
    if not (face and eR and eL):
        raise ValueError("Missing required face/eye layers (輪郭ベース, 白目R, 白目L)")
    eye_bot = max(float(eR["y"]) + float(eR["h"]), float(eL["y"]) + float(eL["h"]))
    eye_h = max(12.0, 0.5 * (float(eR["h"]) + float(eL["h"])))
    w = int(round(float(face["w"]) * 0.88))
    h = int(round(max(36.0, eye_h * 2.55)))
    cx = int(round(0.5 * (float(eR["x"]) + float(eR["w"]) * 0.5 + float(eL["x"]) + float(eL["w"]) * 0.5)))
    x = max(0, cx - w // 2)
    y = max(0, int(round(eye_bot + eye_h * 0.14)))
    return {"x": x, "y": y, "w": max(48, w), "h": max(32, h)}


def render_blush_png(w: int, h: int, rgb: tuple[int, int, int] = DEFAULT_BLUSH, max_alpha: float = 72.0) -> bytes:
    """Render a soft dual-lobe translucent cheek blush sprite matching Celeste's style."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Two soft elliptical Gaussian lobes positioned at x=26% and x=74%, y=36%
    rx = max(8.0, w * 0.165)
    ry = max(6.0, h * 0.28)
    cy = h * 0.36
    gL = np.exp(-0.5 * (((xx - w * 0.26) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    gR = np.exp(-0.5 * (((xx - w * 0.74) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    # Subtle soft wide bridge halo across upper cheeks (very faint)
    gMid = 0.16 * np.exp(-0.5 * (((xx - w * 0.50) / (w * 0.30)) ** 2 + ((yy - cy * 1.06) / (ry * 0.85)) ** 2))
    alpha = np.clip((gL + gR + gMid) * max_alpha, 0, max_alpha)
    # Fade edges cleanly to zero
    fx = np.minimum(xx / max(4.0, w * 0.08), (w - 1 - xx) / max(4.0, w * 0.08))
    fy = np.minimum(yy / max(4.0, h * 0.12), (h - 1 - yy) / max(4.0, h * 0.18))
    alpha *= np.clip(np.minimum(fx, fy), 0.0, 1.0)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = rgb[0]
    rgba[..., 1] = rgb[1]
    rgba[..., 2] = rgb[2]
    rgba[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def valid_guide(guide: dict) -> bool:
    """Exact mirror of `validGuide()` in `forge-src/stage/k2d/painted_expression.js`."""
    def is_curve(a):
        return isinstance(a, list) and len(a) == 5 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in a)

    cheek = guide.get("cheek") or {}
    if not is_curve(guide.get("closed")):
        return False
    if not all(isinstance(cheek.get(k), (int, float)) and math.isfinite(cheek[k]) for k in ("x", "y", "w", "h")):
        return False
    for name in POSES:
        p = (guide.get("poses") or {}).get(name) or {}
        if not all(isinstance(p.get(k), (int, float)) and math.isfinite(p[k]) for k in SCALARS):
            return False
        if not all(is_curve(p.get(k)) for k in CURVES):
            return False
    return True


def build_guide(cid: str, k2d_path: Path, ref_guide: dict | None = None) -> tuple[dict, bytes]:
    """Generate a validated expression guide JSON + blush PNG from a character bundle."""
    ref = ref_guide if ref_guide is not None else json.loads(REF_JSON.read_text(encoding="utf-8"))
    raw, jend, model = read_bundle(k2d_path)
    payload = raw[8 + jend :]
    by = {L.get("name", ""): L for L in model.get("layers", [])}
    face = by.get("輪郭ベース")
    eR = by.get("白目R")
    eL = by.get("白目L")
    if not (face and eR and eL):
        raise ValueError(f"{cid}: missing face or eye layers")

    eye_h = 0.5 * (float(eR["h"]) + float(eL["h"]))
    eye_scale = max(0.35, min(1.25, eye_h / CEL_EYE_H))
    face_scale = max(0.35, min(1.25, float(face["w"]) / CEL_FACE_W))

    closed = _measure_closed_curve(model, payload)
    cheek = _build_cheek_box(model)

    poses_out = {}
    for pname in POSES:
        src = ref["poses"][pname]
        p = {}
        for k in SCALARS:
            p[k] = round(float(src[k]), 4)
        for ck in ("upperR", "lowerR", "upperL", "lowerL"):
            p[ck] = [round(float(v) * eye_scale, 3) for v in src[ck]]
        p["lip"] = [round(float(v) * face_scale, 3) for v in src["lip"]]
        poses_out[pname] = p

    guide = {
        "model": str(model.get("name") or cid),
        "cheek": cheek,
        "closed": closed,
        "poses": poses_out,
        "meta": {
            "generator": "scripts/expression_guide.py",
            "reference": "oc_celeste",
            "eye_scale": round(eye_scale, 4),
            "face_scale": round(face_scale, 4),
            "eye_height_px": round(eye_h, 2),
            "face_width_px": round(float(face["w"]), 2),
        },
    }
    if not valid_guide(guide):
        raise ValueError(f"{cid}: generated guide failed schema validation")

    tint = BLUSH_TINTS.get(cid, DEFAULT_BLUSH)
    png_bytes = render_blush_png(cheek["w"], cheek["h"], rgb=tint, max_alpha=72.0)
    return guide, png_bytes


def register_in_manifest(manifest_path: Path, cid: str, url: str) -> bool:
    if not manifest_path.exists():
        return False
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed = False
    for e in entries:
        if e.get("id") == cid:
            if e.get("expressionGuide") != url:
                e["expressionGuide"] = url
                changed = True
    if changed:
        manifest_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    return changed


def generate_for_char(cid: str, register: bool = False) -> dict:
    k2d = STAGE / f"{cid}.k2d"
    if not k2d.exists():
        raise FileNotFoundError(f"Stage bundle missing: {k2d}")
    guide, png = build_guide(cid, k2d)
    out_dir = STAGE / "expressions"
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / f"{cid}.json"
    pp = out_dir / f"{cid}.png"
    jp.write_text(json.dumps(guide, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pp.write_bytes(png)

    if DIST_STAGE.exists():
        dist_dir = DIST_STAGE / "expressions"
        dist_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(jp, dist_dir / f"{cid}.json")
        shutil.copy2(pp, dist_dir / f"{cid}.png")

    url = f"./expressions/{cid}.json?v=1"
    if register:
        register_in_manifest(STAGE / "manifest.json", cid, url)
        register_in_manifest(DIST_STAGE / "manifest.json", cid, url)
    return {
        "id": cid,
        "json": str(jp),
        "png": str(pp),
        "cheek": guide["cheek"],
        "closed": guide["closed"],
        "eye_scale": guide["meta"]["eye_scale"],
        "face_scale": guide["meta"]["face_scale"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="Character id (e.g. claymore)")
    ap.add_argument("--all", action="store_true", help="Generate for every non-Celeste stage character")
    ap.add_argument("--register", action="store_true", help="Add expressionGuide URL to stage manifests")
    args = ap.parse_args()

    if args.all:
        manifest = json.loads((STAGE / "manifest.json").read_text(encoding="utf-8"))
        cids = [e["id"] for e in manifest if e["id"] != "oc_celeste"]
    elif args.id:
        cids = [args.id]
    else:
        ap.error("Specify --id <char> or --all")

    for cid in cids:
        res = generate_for_char(cid, register=args.register)
        print(
            f"[expr] {cid:20} eye_s={res['eye_scale']:.2f} face_s={res['face_scale']:.2f} "
            f"cheek={res['cheek']} closed={res['closed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
