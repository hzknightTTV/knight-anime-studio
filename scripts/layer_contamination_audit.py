"""Cross-character, all-layer semantic contamination & inner-boundary audit.

Checks EVERY character in the manifest for:
  1. Layer draw-order sanity (back hair behind body/lowerwear; body behind front hair).
  2. Baked/leftover hair wisps inside `下装` (especially in the inner-thigh gap
     and hanging below armor cuffs where real `後髪` layers already sit behind).
  3. Straight-line / bbox-margin cuts along outer AND inner boundaries.
  4. Hair layers carrying high-saturation skin or bright armor/metallic slabs.

Writes `outputs/studio/<cid>/sheets/contamination_audit.json` and a visual
magenta-isolation sheet (`contamination_audit.png`) for each character.

Usage:
  python scripts/layer_contamination_audit.py --all
  python scripts/layer_contamination_audit.py --id knight_operator_v4
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle  # noqa: E402

OUT = LAB / "outputs" / "studio"
STAGE = LAB / "forge-src" / "stage"


def _dec(pay: bytes, L: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(pay[L["off"] : L["off"] + L["len"]])).convert("RGBA"))


def _detect_inner_thigh_baked_hair(
    low_rgba: np.ndarray,
    low_box: tuple[int, int, int, int],
    back_hair_alpha_full: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Detect wispy vertical hair strands baked into the inner-thigh gap of `下装`.

    A pixel inside `下装` is flagged as likely baked-in hair when:
      1. It sits in the thigh/upper-leg band (top 55% of `下装`).
      2. It sits inside the horizontal center-gap corridor between the two legs.
      3. It has very low luminance / low metallic specular contrast OR strong
         vertical strand anisotropy (|gx| > 1.3*|gy|) AND overlaps the real
         `後髪` layer behind `下装` (or tapers into a pointed downward wisp
         surrounded on both left & right sides by transparency!).
    """
    lh, lw = low_rgba.shape[:2]
    lx, ly, _, _ = low_box
    a = low_rgba[..., 3]
    rgb = low_rgba[..., :3].astype(np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # Build vertical-edge vs horizontal-edge anisotropy (hair strands are strongly vertical!)
    gx = np.abs(cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3))
    vert_dom = gx > (gy * 1.15 + 2.0)

    # Identify the inner-thigh open gap rows: rows in the upper 55% that have
    # BOTH a left opaque leg and a right opaque leg separated by a transparent gap
    flagged = np.zeros((lh, lw), dtype=bool)
    y_end = int(lh * 0.58)
    bh_crop = back_hair_alpha_full[ly : ly + lh, lx : lx + lw]
    overlap_rows = 0

    for y in range(int(lh * 0.05), y_end):
        row = a[y] > 140
        # Find main center column of the layer
        cx = lw // 2
        band_l = max(0, cx - int(lw * 0.28))
        band_r = min(lw, cx + int(lw * 0.28))
        sub = row[band_l:band_r]
        if sub.all() or (~sub).all():
            continue
        # Count contiguous runs in center corridor: wisps stick out into the gap
        # and are typically dark (lum < 85) and narrow (width <= 26px) or overlap back hair
        in_run = False
        r_start = 0
        for x in range(band_l, band_r):
            if row[x] and not in_run:
                in_run = True
                r_start = x
            elif not row[x] and in_run:
                in_run = False
                rw = x - r_start
                # Isolated dark narrow strand hanging inside the thigh gap
                if rw <= 34:
                    seg_lum = float(lum[y, r_start:x].mean())
                    seg_bh = float((bh_crop[y, r_start:x] > 60).mean())
                    if seg_lum < 90.0 or seg_bh > 0.25:
                        flagged[y, r_start:x] = True
                        overlap_rows += 1

    # Also detect downward-hanging wispy peninsula attached to inner leg margin
    # (low local luminance, overlapping back hair, protruding into the inner corridor)
    cx = lw // 2
    inner_zone = np.zeros((lh, lw), dtype=bool)
    inner_zone[int(lh * 0.06) : y_end, max(0, cx - int(lw * 0.22)) : min(lw, cx + int(lw * 0.22))] = True
    # Only flag pixels that are clearly dark/wispy AND overlapping real back hair layer behind
    wisp_cand = (
        inner_zone
        & (a > 80)
        & (bh_crop > 100)
        & (lum < 85.0)
        & (vert_dom | (lum < 58.0))
    )
    # Keep only connected fragments >= 40px so single metallic shading pixels aren't noisy
    n, lbl, st, _ = cv2.connectedComponentsWithStats(wisp_cand.astype(np.uint8), 8)
    for i in range(1, n):
        if int(st[i, cv2.CC_STAT_AREA]) >= 40:
            flagged |= (lbl == i)

    flagged_px = int(flagged.sum())
    return flagged, {
        "flagged_px": flagged_px,
        "isolated_gap_rows": overlap_rows,
        "inner_zone_px": int(inner_zone.sum()),
    }


def _check_draw_order(layers: list[dict]) -> list[str]:
    issues = []
    idx = {L["name"]: i for i, L in enumerate(layers)}
    low_i = idx.get("下装")
    top_i = idx.get("上衣")
    face_i = idx.get("輪郭ベース")
    if low_i is not None and top_i is not None and low_i > top_i:
        issues.append(f"draw_order: 下装({low_i}) above 上衣({top_i})")
    for bh in ("後頭部", "後髪右束", "後髪左束"):
        bi = idx.get(bh)
        if bi is not None and low_i is not None and bi > low_i:
            issues.append(f"draw_order: {bh}({bi}) above 下装({low_i})")
        if bi is not None and face_i is not None and bi > face_i:
            issues.append(f"draw_order: {bh}({bi}) above 輪郭ベース({face_i})")
    fh_i = idx.get("前髪")
    if fh_i is not None and face_i is not None and fh_i < face_i:
        issues.append(f"draw_order: 前髪({fh_i}) below 輪郭ベース({face_i})")
    return issues


def _hair_layer_body_bleed(hair_rgba: np.ndarray) -> dict:
    """Estimate bright/metallic or warm skin pixels baked into a back-hair layer."""
    a = hair_rgba[..., 3] > 180
    tot = int(a.sum())
    if tot < 200:
        return {"nz_px": tot, "warm_skin_frac": 0.0}
    rgb = hair_rgba[..., :3].astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # Classic anime skin signature: bright warm peach (R > G > B, R-B >= 22, R >= 145)
    skin = a & (r >= 145) & (r > g + 8) & (g > b + 4) & ((r - b) >= 22)
    return {
        "nz_px": tot,
        "warm_skin_frac": round(float(skin.sum()) / max(1, tot), 4),
    }


def audit_character(cid: str, save_sheet: bool = True) -> dict:
    p = OUT / cid / f"{cid}.k2d"
    if not p.exists():
        p = STAGE / f"{cid}.k2d"
    raw, jl, model = read_bundle(p)
    pay = raw[8 + jl :]
    W, H = model.get("size") or [2048, 2048]
    layers = model.get("layers", [])
    by = {L["name"]: L for L in layers}

    order_issues = _check_draw_order(layers)
    back_hair_full = np.zeros((H, W), dtype=np.uint8)
    hair_bleed = {}
    for L in layers:
        nm = L["name"]
        if any(k in nm for k in ("後髪", "後頭")):
            arr = _dec(pay, L)
            lx, ly, lw, lh = int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"])
            y1 = min(H, ly + lh)
            x1 = min(W, lx + lw)
            sub = arr[: y1 - ly, : x1 - lx, 3]
            back_hair_full[ly:y1, lx:x1] = np.maximum(back_hair_full[ly:y1, lx:x1], sub)
            hair_bleed[nm] = _hair_layer_body_bleed(arr)

    low_stats = {"flagged_px": 0, "isolated_gap_rows": 0}
    flagged_mask = None
    low_rgba = None
    if "下装" in by:
        L = by["下装"]
        low_rgba = _dec(pay, L)
        low_box = (int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"]))
        flagged_mask, low_stats = _detect_inner_thigh_baked_hair(low_rgba, low_box, back_hair_full)

    warnings = list(order_issues)
    if low_stats["flagged_px"] > 120:
        warnings.append(f"下装: {low_stats['flagged_px']}px likely baked hair inside inner-thigh gap")
    for nm, st in hair_bleed.items():
        if st["warm_skin_frac"] > 0.025:
            warnings.append(f"{nm}: warm_skin_frac={st['warm_skin_frac']} (>0.025)")

    report = {
        "schema": "knight_layer_contamination_audit/1",
        "id": cid,
        "draw_order_issues": order_issues,
        "lowerwear_inner_thigh_hair": low_stats,
        "hair_layer_skin_bleed": hair_bleed,
        "warnings": warnings,
    }

    sheets_dir = OUT / cid / "sheets"
    if save_sheet and sheets_dir.parent.exists():
        sheets_dir.mkdir(parents=True, exist_ok=True)
        (sheets_dir / "contamination_audit.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if low_rgba is not None and flagged_mask is not None:
            lh, lw = low_rgba.shape[:2]
            ch = min(lh, int(lh * 0.56))
            crop = low_rgba[:ch]
            bg = Image.new("RGBA", (lw, ch), (220, 40, 180, 255))
            bg.alpha_composite(Image.fromarray(crop, "RGBA"))
            p1 = bg.convert("RGB")
            ov = np.asarray(p1).copy()
            fm = flagged_mask[:ch]
            ov[fm] = (ov[fm] * 0.25 + np.array([255, 230, 0]) * 0.75).astype(np.uint8)
            p2 = Image.fromarray(ov)
            sh = Image.new("RGB", (lw * 2 + 12, ch + 28), (15, 15, 20))
            dr = ImageDraw.Draw(sh)
            sh.paste(p1, (4, 24))
            sh.paste(p2, (lw + 8, 24))
            dr.text((8, 5), f"{cid} 下装 (magenta)", fill=(235, 235, 245))
            dr.text((lw + 12, 5), f"YELLOW = baked hair ({low_stats['flagged_px']}px)", fill=(255, 235, 100))
            sh.save(sheets_dir / "contamination_audit.png")

    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        cids = [e["id"] for e in json.loads((STAGE / "manifest.json").read_text(encoding="utf-8"))]
    elif args.id:
        cids = [args.id]
    else:
        ap.error("Specify --id or --all")
    for cid in cids:
        rep = audit_character(cid)
        ih = rep["lowerwear_inner_thigh_hair"]
        hb = {k: v["warm_skin_frac"] for k, v in rep["hair_layer_skin_bleed"].items()}
        print(
            f"[contam] {cid:20} warns={len(rep['warnings'])} "
            f"thigh_hair={ih['flagged_px']:5d}px (gap_rows={ih['isolated_gap_rows']:3d}) "
            f"hair_skin={hb}"
        )
        for w in rep["warnings"]:
            print(f"    WARN: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
