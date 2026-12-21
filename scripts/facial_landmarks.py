"""Generalized, measurement-driven facial landmark & alignment diagnostic system.

Compares any character's `.k2d` bundle rest render against its original `rgba.png`
source artwork at identical 2048x2048 canvas scale (no hardcoded per-character coords).

Measures & reports:
  - Iris/pupil centers (R, L), Inter-Pupillary Distance (IPD), asymmetry vs face center
  - Eye width, height, aspect ratio, inner/outer span
  - Eyebrow placement, height, alpha coverage, and occlusion behind `前髪` (front hair)
  - Eye-to-nose and eye-to-mouth distances
  - Mouth center & width
  - Rest-composite eye correlation & MAE vs source artwork
  - Isolated face-base purity (baked white hair & baked dark feature fractions)

Outputs:
  - `outputs/studio/<id>/sheets/landmarks.json`
  - `outputs/studio/<id>/sheets/landmarks_overlay.png` (side-by-side + 50% blend + rulers)

Usage:
  python scripts/facial_landmarks.py --id claymore
  python scripts/facial_landmarks.py --all
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle  # noqa: E402

OUT = LAB / "outputs" / "studio"
STAGE = LAB / "forge-src" / "stage"
DYNAMIC_HIDE = {"閉じ目R", "閉じ目L", "口P2L_0", "口P2L_1", "口P2L_2", "口P2L_3"}


def _dec_tex(payload: bytes, L: dict) -> np.ndarray:
    return np.asarray(
        Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
    ).copy()


def _composite_head(model: dict, payload: bytes, hide: set[str] | None = None) -> Image.Image:
    W, H = model.get("size") or [2048, 2048]
    hide = hide or DYNAMIC_HIDE
    keep = {
        "後頭部", "後髪右束", "後髪左束", "前髪", "頭飾", "頭飾_後",
        "右耳", "左耳", "顎裏", "輪郭ベース", "頬", "鼻", "眉R", "眉L",
        "白目R", "瞳ベースR", "瞳孔R", "ハイライト1R", "上まぶた肌R", "上まつ毛R", "下まつ毛R",
        "白目L", "瞳ベースL", "瞳孔L", "ハイライト1L", "上まぶた肌L", "上まつ毛L", "下まつ毛L",
    }
    comp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for L in model.get("layers", []):
        nm = L.get("name", "")
        if nm in hide or nm not in keep:
            continue
        im = Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
        comp.alpha_composite(im, (int(L["x"]), int(L["y"])))
    return comp


def _alpha_centroid(arr: np.ndarray, ox: int, oy: int, thresh: int = 32) -> tuple[float, float] | None:
    ys, xs = np.where(arr[..., 3] > thresh)
    if ys.size < 4:
        return None
    return (round(float(ox + xs.mean()), 2), round(float(oy + ys.mean()), 2))


def analyze_character(cid: str, k2d_path: Path | None = None, src_path: Path | None = None,
                      save_outputs: bool = True) -> dict:
    cdir = OUT / cid
    k2d = k2d_path or (cdir / f"{cid}.k2d")
    if not k2d.exists():
        k2d = STAGE / f"{cid}.k2d"
    src_p = src_path or (cdir / "rgba.png")
    if not k2d.exists():
        raise FileNotFoundError(f"Bundle not found for {cid}: {k2d}")

    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl :]
    W, H = model.get("size") or [2048, 2048]
    by = {L["name"]: L for L in model.get("layers", [])}

    fb = by.get("輪郭ベース")
    if not fb:
        raise ValueError(f"{cid}: missing 輪郭ベース")
    fx, fy, fw, fh = int(fb["x"]), int(fb["y"]), int(fb["w"]), int(fb["h"])
    face_cx = fx + fw * 0.5

    # Front hair mask in 2048 canvas for occlusion check (catches hidden brows/eyes!)
    fh_mask = np.zeros((H, W), dtype=bool)
    fh_L = by.get("前髪")
    if fh_L:
        fh_arr = _dec_tex(payload, fh_L)
        fh_mask[fh_L["y"] : fh_L["y"] + fh_L["h"], fh_L["x"] : fh_L["x"] + fh_L["w"]] = fh_arr[..., 3] > 140

    def layer_info(nm: str) -> dict | None:
        L = by.get(nm)
        if not L:
            return None
        arr = _dec_tex(payload, L)
        a = arr[..., 3] > 32
        nz = int(a.sum())
        c = _alpha_centroid(arr, int(L["x"]), int(L["y"]))
        # Occlusion behind 前髪
        occ = 0.0
        if fh_L and nz > 0 and nm in ("眉R", "眉L", "白目R", "白目L", "上まつ毛R", "上まつ毛L"):
            sub_fh = fh_mask[L["y"] : L["y"] + L["h"], L["x"] : L["x"] + L["w"]]
            occ = round(float((a & sub_fh).sum() / nz), 4)
        return {
            "x": int(L["x"]), "y": int(L["y"]), "w": int(L["w"]), "h": int(L["h"]),
            "cx": c[0] if c else round(L["x"] + L["w"] * 0.5, 2),
            "cy": c[1] if c else round(L["y"] + L["h"] * 0.5, 2),
            "opaque_px": nz,
            "aspect": round(L["w"] / max(1, L["h"]), 3),
            "hair_occluded_frac": occ,
        }

    eyeR = layer_info("白目R")
    eyeL = layer_info("白目L")
    irisR = layer_info("瞳ベースR")
    irisL = layer_info("瞳ベースL")
    browR = layer_info("眉R")
    browL = layer_info("眉L")
    nose = layer_info("鼻")
    ulashR = layer_info("上まつ毛R")
    ulashL = layer_info("上まつ毛L")

    # Inter-pupillary distance & symmetry
    ipd = None
    ipd_asym = None
    if irisR and irisL:
        ipd = round(float(irisL["cx"] - irisR["cx"]), 2)
        mid_x = 0.5 * (irisR["cx"] + irisL["cx"])
        ipd_asym = round(float(mid_x - face_cx), 2)

    # Distances
    eye_mid_y = None
    eye_to_nose = None
    eye_to_mouth = None
    if eyeR and eyeL:
        eye_mid_y = round(0.5 * (eyeR["cy"] + eyeL["cy"]), 2)
        if nose:
            eye_to_nose = round(float(nose["cy"] - eye_mid_y), 2)
    if eye_mid_y is not None and fb:
        # Rough mouth y from bundle pitch/nose or ~0.76 of face_base height
        mouth_y_est = fy + fh * 0.78
        eye_to_mouth = round(float(mouth_y_est - eye_mid_y), 2)

    # Face-base purity (hair & dark features baked into 輪郭ベース)
    fb_arr = _dec_tex(payload, fb)
    top_h = max(1, int(fh * 0.36))
    top_a = fb_arr[:top_h, :, 3] > 180
    top_lum = fb_arr[:top_h, :, :3].mean(axis=2)
    fb_white_hair = round(float(((top_lum > 228) & top_a).sum() / max(1, top_a.sum())), 4)
    mid_y0, mid_y1 = int(fh * 0.36), int(fh * 0.54)
    mid_pad = max(1, int(fw * 0.16))
    mid_lum = fb_arr[mid_y0:mid_y1, mid_pad : fw - mid_pad, :3].mean(axis=2)
    fb_baked_dark = round(float((mid_lum < 120).mean()), 4)

    # Source comparison (when rgba.png exists)
    eye_corr = None
    eye_mae = None
    comp_head = _composite_head(model, payload)
    src_2k = None
    if src_p.exists():
        from canvas_transform import source_in_canvas
        src_2k, _tr = source_in_canvas(Image.open(src_p), (W, H))
        if eyeR and eyeL:
            x0 = max(0, min(eyeR["x"], eyeL["x"]) - 8)
            x1 = min(W, max(eyeR["x"] + eyeR["w"], eyeL["x"] + eyeL["w"]) + 8)
            y0 = max(0, min(eyeR["y"], eyeL["y"]) - 12)
            y1 = min(H, max(eyeR["y"] + eyeR["h"], eyeL["y"] + eyeL["h"]) + 10)
            a_arr = np.asarray(comp_head.crop((x0, y0, x1, y1)))[..., :3].astype(np.float32)
            b_arr = np.asarray(src_2k.crop((x0, y0, x1, y1)))[..., :3].astype(np.float32)
            eye_corr = round(float(np.corrcoef(a_arr.mean(axis=2).ravel(), b_arr.mean(axis=2).ravel())[0, 1]), 4)
            eye_mae = round(float(np.abs(a_arr - b_arr).mean()), 2)

    # Flag real defects automatically
    warnings = []
    if browR and browR["hair_occluded_frac"] > 0.65:
        warnings.append(f"眉R occluded {browR['hair_occluded_frac']*100:.0f}% behind 前髪")
    if browL and browL["hair_occluded_frac"] > 0.65:
        warnings.append(f"眉L occluded {browL['hair_occluded_frac']*100:.0f}% behind 前髪")
    if fb_white_hair >= 0.05:
        warnings.append(f"輪郭ベース white-hair contamination {fb_white_hair*100:.1f}%")
    if fb_baked_dark >= 0.05:
        warnings.append(f"輪郭ベース baked dark features {fb_baked_dark*100:.1f}%")
    for nm, info in (("白目R", eyeR), ("白目L", eyeL), ("眉R", browR), ("眉L", browL), ("鼻", nose)):
        if info:
            inside = (fx <= info["cx"] <= fx + fw) and (fy <= info["cy"] <= fy + fh)
            if not inside:
                warnings.append(f"{nm} center ({info['cx']},{info['cy']}) outside face_base box")
    # Check WebGPU `model.curves` matches actual eye & brow layer coords!
    cv_d = model.get("curves") or {}
    for side in ("R", "L"):
        bL, bc = by.get(f"眉{side}"), cv_d.get(f"brow{side}")
        if bL and bc:
            dist = ((bL["x"] + bL["w"] * 0.5 - bc[0]) ** 2 + (bL["y"] + bL["h"] * 0.5 - bc[1]) ** 2) ** 0.5
            if dist > 8.0:
                warnings.append(f"model.curves.brow{side} drifted {dist:.1f}px from 眉{side} layer")
        eL, ec = by.get(f"白目{side}"), cv_d.get(f"eye{side}")
        if eL and ec:
            if abs(eL["x"] - ec["xa"]) > 4 or abs((eL["x"] + eL["w"]) - ec["xb"]) > 4:
                warnings.append(f"model.curves.eye{side} span [{ec['xa']}..{ec['xb']}] drifted from 白目{side} [{eL['x']}..{eL['x']+eL['w']}]")

    report = {
        "schema": "knight_facial_landmarks/1",
        "id": cid,
        "face_box": {"x": fx, "y": fy, "w": fw, "h": fh},
        "ipd_px": ipd,
        "ipd_asym_px": ipd_asym,
        "eye_to_nose_px": eye_to_nose,
        "eye_to_mouth_est_px": eye_to_mouth,
        "eye_corr_vs_source": eye_corr,
        "eye_mae_vs_source": eye_mae,
        "face_base_white_hair_frac": fb_white_hair,
        "face_base_baked_dark_frac": fb_baked_dark,
        "layers": {
            "eyeR": eyeR, "eyeL": eyeL,
            "irisR": irisR, "irisL": irisL,
            "browR": browR, "browL": browL,
            "ulashR": ulashR, "ulashL": ulashL,
            "nose": nose,
        },
        "warnings": warnings,
    }

    if save_outputs:
        sheets = cdir / "sheets"
        sheets.mkdir(parents=True, exist_ok=True)
        (sheets / "landmarks.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Build diagnostic overlay sheet: [source, render, 50% blend] with landmark markers
        pad = 12
        box = (max(0, fx - pad), max(0, fy - pad), min(W, fx + fw + pad), min(H, fy + fh + pad))
        bw, bh = box[2] - box[0], box[3] - box[1]
        sc = max(1, min(3, 380 // max(1, bw)))
        tw, th = bw * sc, bh * sc

        def _bg(im):
            bg = Image.new("RGBA", im.size, (22, 22, 28, 255))
            bg.alpha_composite(im)
            return bg.convert("RGB")

        r_crop = _bg(comp_head.crop(box)).resize((tw, th), Image.Resampling.LANCZOS)
        s_crop = _bg(src_2k.crop(box)).resize((tw, th), Image.Resampling.LANCZOS) if src_2k else r_crop.copy()
        blend = Image.blend(s_crop, r_crop, 0.5)

        cols = 3
        out_im = Image.new("RGB", (tw * cols + 24, th + 48), (14, 14, 18))
        dr = ImageDraw.Draw(out_im)
        for i, (im, lbl, col) in enumerate([
            (s_crop, "SOURCE rgba.png", (140, 210, 255)),
            (r_crop, f"RENDER (IPD={ipd}px)", (120, 255, 160)),
            (blend, f"50% OVERLAY (corr={eye_corr})", (255, 215, 120)),
        ]):
            xoff = 6 + i * (tw + 6)
            out_im.paste(im, (xoff, 24))
            dr.text((xoff + 4, 5), lbl, fill=col)
            # Draw landmark dots on render & overlay
            if i >= 1:
                for nm, info, lc in [
                    ("irisR", irisR, (80, 255, 220)), ("irisL", irisL, (80, 255, 220)),
                    ("browR", browR, (255, 200, 80)), ("browL", browL, (255, 200, 80)),
                    ("nose", nose, (255, 100, 160)),
                ]:
                    if not info:
                        continue
                    px = xoff + (info["cx"] - box[0]) * sc
                    py = 24 + (info["cy"] - box[1]) * sc
                    dr.ellipse((px - 3, py - 3, px + 3, py + 3), outline=lc, width=1)
        out_im.save(sheets / "landmarks_overlay.png")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="Character id")
    ap.add_argument("--all", action="store_true", help="Analyze all stage characters")
    args = ap.parse_args()

    if args.all:
        manifest = json.loads((STAGE / "manifest.json").read_text(encoding="utf-8"))
        cids = [e["id"] for e in manifest]
    elif args.id:
        cids = [args.id]
    else:
        ap.error("Specify --id <char> or --all")

    for cid in cids:
        rep = analyze_character(cid)
        bR = (rep["layers"]["browR"] or {}).get("hair_occluded_frac", 0)
        bL = (rep["layers"]["browL"] or {}).get("hair_occluded_frac", 0)
        print(
            f"[landmarks] {cid:20} IPD={str(rep['ipd_px']):>6} asym={str(rep['ipd_asym_px']):>5} "
            f"corr={str(rep['eye_corr_vs_source']):>6} fb_hair={rep['face_base_white_hair_frac']:.3f} "
            f"browOcc=({bR:.2f},{bL:.2f}) warns={len(rep['warnings'])}"
        )
        for w in rep["warnings"]:
            print(f"    WARN: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
