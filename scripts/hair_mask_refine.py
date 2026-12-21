"""Generalized hairline & foreground-hair alpha refinement tool (`前髪`).

Fixes jagged stair-stepped inner hairline edges, stray detached pixel specks,
and skin-tinted edge bleed/halos while preserving legitimate fine wisps and
the character's original DreamShaper hairstyle.

Usage:
  python scripts/hair_mask_refine.py --id claymore --apply
  python scripts/hair_mask_refine.py --id knight_operator_v6 --apply
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle, write_bundle  # noqa: E402

OUT = LAB / "outputs" / "studio"
STAGE = LAB / "forge-src" / "stage"
DIST_STAGE = LAB / "forge-src" / "pages_dist" / "stage"


def _dec_tex(payload: bytes, L: dict) -> np.ndarray:
    return np.asarray(
        Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
    ).copy()


def _enc_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def refine_front_hair(rgba: np.ndarray, min_speck_px: int = 20, aa_sigma: float = 0.72,
                      decon_warm: bool = True) -> tuple[np.ndarray, dict]:
    """Smooth jagged hairline alpha edges, remove tiny detached specks, and
    decontaminate warm skin-tinted edge halos without erasing real strands."""
    out = rgba.copy().astype(np.float32)
    a = out[..., 3]

    # 1. Prune tiny isolated floating specks (< min_speck_px)
    mask = (a > 18).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    removed_px = 0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < min_speck_px:
            out[..., 3][lbl == i] = 0.0
            removed_px += area

    # 2. Gentle anti-aliasing ONLY on the thin boundary band (keeps interior 100% sharp!)
    a_clean = out[..., 3]
    a_blur = cv2.GaussianBlur(a_clean, (0, 0), aa_sigma)
    edge_band = (a_clean > 6) & (a_clean < 248)
    # Also softly smooth any harsh 0->255 staircase boundary pixels
    dil = cv2.dilate((a_clean > 200).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ero = cv2.erode((a_clean > 200).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    stair = dil & (~ero)
    use_blur = edge_band | stair
    out[..., 3] = np.where(use_blur, a_clean * 0.35 + a_blur * 0.65, a_clean)
    # Gently suppress ultra-faint dirty fringe (< 22)
    out[..., 3] = np.where(out[..., 3] < 22, out[..., 3] * 0.25, out[..., 3])

    # 3. Edge color decontamination: pull warm skin-tinted semi-transparent halo pixels
    #    toward nearest solid interior hair RGB so no pink/brown seam sits on the forehead
    decon_px = 0
    if decon_warm:
        solid = out[..., 3] > 210
        rim = (out[..., 3] > 10) & (~cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool))
        if solid.sum() > 200:
            rgb = out[..., :3]
            w_s = solid.astype(np.float32)
            num = cv2.GaussianBlur(rgb * w_s[..., None], (0, 0), 3.0)
            den = cv2.GaussianBlur(w_s, (0, 0), 3.0)[..., None]
            fill = np.where(den > 1e-4, num / np.maximum(1e-4, den), rgb)
            # Detect warm/skin-shifted pixels relative to the solid interior hair median
            hair_med = np.median(rgb[solid], axis=0)
            base_warm = float(hair_med[0] - hair_med[2])
            pix_warm = rgb[..., 0] - rgb[..., 2]
            is_warm_bleed = rim & ((pix_warm - base_warm) > 12.0)
            decon_px = int(is_warm_bleed.sum())
            if decon_px > 0:
                out[..., :3][is_warm_bleed] = rgb[is_warm_bleed] * 0.25 + fill[is_warm_bleed] * 0.75

    out = np.clip(out, 0, 255).astype(np.uint8)
    stats = {
        "specks_removed_px": removed_px,
        "edge_aa_px": int(use_blur.sum()),
        "decontaminated_px": decon_px,
    }
    return out, stats


def _rebuild_bundle(model: dict, old_payload: bytes, replacements: dict[str, bytes]) -> tuple[dict, bytes]:
    nm = json.loads(json.dumps(model))
    parts = []
    off = 0
    for L in nm["layers"]:
        name = L.get("name", "")
        blob = replacements[name] if name in replacements else old_payload[L["off"] : L["off"] + L["len"]]
        L["off"] = off
        L["len"] = len(blob)
        parts.append(blob)
        off += len(blob)
    return nm, b"".join(parts)


def run_for_char(cid: str, apply: bool = False) -> dict:
    cdir = OUT / cid
    cur_p = cdir / f"{cid}.k2d"
    raw, jl, model = read_bundle(cur_p)
    pay = raw[8 + jl :]
    by = {L["name"]: L for L in model["layers"]}
    if "前髪" not in by:
        raise ValueError(f"{cid}: no 前髪 layer")

    old_fh = _dec_tex(pay, by["前髪"])
    new_fh, stats = refine_front_hair(old_fh)
    print(f"[hair_mask] {cid}: {stats}")

    staged_p = cdir / f"{cid}.hairmasked.k2d"
    new_m, new_pay = _rebuild_bundle(model, pay, {"前髪": _enc_png(new_fh)})
    write_bundle(staged_p, new_m, new_pay)
    new_sha = hashlib.sha256(staged_p.read_bytes()).hexdigest()[:10]

    # Save enlarged A/B visual comparison on red bg (shows halo/jagged cleanup clearly!)
    def on_red(arr):
        im = Image.fromarray(arr, "RGBA")
        bg = Image.new("RGBA", im.size, (180, 30, 60, 255))
        bg.alpha_composite(im)
        return bg.convert("RGB")

    # Crop central hairline band of 前髪
    h, w = old_fh.shape[:2]
    crop = (int(w * 0.14), int(h * 0.18), int(w * 0.86), int(h * 0.62))
    b_im = on_red(old_fh).crop(crop)
    a_im = on_red(new_fh).crop(crop)
    sc = 2
    tw, th = b_im.width * sc, b_im.height * sc
    sheet = Image.new("RGB", (tw * 2 + 16, th + 32), (14, 14, 18))
    dr = ImageDraw.Draw(sheet)
    sheet.paste(b_im.resize((tw, th), Image.Resampling.LANCZOS), (4, 24))
    sheet.paste(a_im.resize((tw, th), Image.Resampling.LANCZOS), (tw + 12, 24))
    dr.text((8, 5), f"{cid} BEFORE hairline", fill=(255, 140, 140))
    dr.text((tw + 16, 5), f"{cid} AFTER (decon={stats['decontaminated_px']}px)", fill=(120, 255, 160))
    ab_p = cdir / f"{cid}_hair_mask_ab.png"
    sheet.save(ab_p)

    if apply:
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = cdir / f"{cid}.k2d.pre_hairmask_{ts}"
        shutil.copy2(cur_p, bak)
        shutil.copy2(staged_p, cur_p)
        ch_p = LAB / "studio" / cid / "character.json"
        if ch_p.exists():
            ch = json.loads(ch_p.read_text(encoding="utf-8"))
            ch.setdefault("rig", {})["sha256"] = new_sha
            ch.setdefault("history", []).append({
                "stage": "hair_mask_refine",
                "when": ts,
                "sha256": new_sha,
                "stats": stats,
            })
            ch_p.write_text(json.dumps(ch, indent=2, ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPTS / "register_stage_char.py"), "--k2d", str(cur_p), "--id", cid], check=True)
        shutil.copy2(STAGE / f"{cid}.k2d", DIST_STAGE / f"{cid}.k2d")
        shutil.copy2(STAGE / "manifest.json", DIST_STAGE / "manifest.json")
        subprocess.run([sys.executable, str(SCRIPTS / "production_sheets.py"), "--id", cid], check=True)
    return {"id": cid, "sha": new_sha, "ab": str(ab_p), **stats}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    run_for_char(args.id, apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
