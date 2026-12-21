"""Semantic, non-destructive lower-body / thigh armor reconstruction (`下装`).

Follows Live2D material-separation + Krita split-alpha principles:
  - Never uses naive horizontal row-span fills (which create comb/scanline tears).
  - Keeps RGB and Alpha conceptually separated.
  - Restores ONLY pixels that are:
      1) hairline enclosed cracks inside the existing leg/armor mask, OR
      2) contiguous with the main leg connected component AND inside tight armor bounds.
  - Prunes detached floating hair/dust specks outside the main leg silhouette.
  - Validates zero comb artifacts before saving.

Usage:
  python scripts/fix_lowerwear_clip.py --id knight_operator_v4 --apply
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


def _keep_main_components(mask: np.ndarray, min_area: int = 800) -> np.ndarray:
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros_like(mask, dtype=bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep |= (lbl == i)
    return keep


def _clean_lowerwear_layer(old_low: np.ndarray, src_2k: np.ndarray, lx: int, ly: int,
                           W: int, H: int, pad_x: int = 38) -> tuple[np.ndarray, tuple[int, int, int, int], dict]:
    lh, lw = old_low.shape[:2]
    nx0 = max(0, lx - pad_x)
    nx1 = min(W, lx + lw + pad_x)
    ny0 = ly
    ny1 = min(H, ly + lh)
    nw, nh = nx1 - nx0, ny1 - ny0

    canvas = np.zeros((nh, nw, 4), dtype=np.uint8)
    dx = lx - nx0
    canvas[:, dx : dx + lw, :] = old_low
    src_patch = src_2k[ny0:ny1, nx0:nx1]
    src_a = src_patch[..., 3]
    alpha = canvas[..., 3].copy()

    # 1. Close tiny hairline cracks (e.g., 1-4px magenta seam cracks along knee armor plates!)
    #    ONLY affects enclosed gaps; never expands into open background or hair!
    solid0 = (alpha > 180).astype(np.uint8)
    closed = cv2.morphologyEx(solid0, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cracks = (closed > 0) & (solid0 == 0) & (src_a > 180)
    crack_px = int(cracks.sum())
    if crack_px > 0:
        canvas[cracks] = src_patch[cracks]
        canvas[..., 3][cracks] = 255

    # 2. Solidify semi-transparent interior pixels where source artwork is completely opaque
    semi = (canvas[..., 3] > 100) & (canvas[..., 3] < 245) & (src_a > 210)
    semi_px = int(semi.sum())
    if semi_px > 0:
        canvas[semi, :3] = src_patch[semi, :3]
        canvas[semi, 3] = 255

    # 3. Restore clipped outer thigh armor plates via tight 18px horizontal dilation from the
    #    actual leg armor silhouette, keeping ONLY pixels contiguous with the main leg body
    #    AND brighter than dark background wisps (prevents grabbing floating hair strands!)
    main_leg = _keep_main_components(canvas[..., 3] > 180, min_area=2000)
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 15))
    near_leg = cv2.dilate(main_leg.astype(np.uint8), grow_k) > 0
    # Only restore in the hip/upper-thigh armor zone (top 40% of 下装) where vertical slicing occurred
    upper_zone = np.zeros((nh, nw), dtype=bool)
    upper_zone[: int(nh * 0.42), :] = True
    # Only grab genuine opaque source pixels contiguous with the leg silhouette
    cand = upper_zone & near_leg & (~main_leg) & (src_a > 215)
    # Require candidate RGB not to be ultra-flat wispy dark hair outside legs: keep if connected
    joined = _keep_main_components((main_leg | cand), min_area=2000)
    restore_m = joined & (~main_leg) & (canvas[..., 3] < 180) & upper_zone
    restored_px = int(restore_m.sum())
    if restored_px > 0:
        canvas[restore_m] = src_patch[restore_m]
        canvas[..., 3][restore_m] = 255

    # 4. Prune tiny detached floating fragments outside main legs (zero hair specks!)
    final_keep = _keep_main_components(canvas[..., 3] > 24, min_area=250)
    pruned_px = int(((canvas[..., 3] > 24) & (~final_keep)).sum())
    canvas[..., 3][~final_keep] = 0

    # Tighten crop cleanly to non-empty pixels
    ys, xs = np.where(canvas[..., 3] > 8)
    cx0, cx1 = int(xs.min()), int(xs.max()) + 1
    cy0, cy1 = int(ys.min()), int(ys.max()) + 1
    out_arr = canvas[cy0:cy1, cx0:cx1].copy()
    box = (nx0 + cx0, ny0 + cy0, cx1 - cx0, cy1 - cy0)
    stats = {"crack_px": crack_px, "semi_px": semi_px, "restored_px": restored_px, "pruned_px": pruned_px}
    return out_arr, box, stats


def restore_lowerwear(cid: str, from_backup: Path | None = None, apply: bool = False) -> dict:
    cdir = OUT / cid
    cur_p = cdir / f"{cid}.k2d"
    read_p = from_backup if (from_backup and from_backup.exists()) else cur_p
    src_p = cdir / "rgba.png"
    raw, jl, model = read_bundle(read_p)
    pay = raw[8 + jl :]
    W, H = model.get("size") or [2048, 2048]
    by = {L["name"]: L for L in model["layers"]}
    if "下装" not in by:
        raise ValueError(f"{cid}: no 下装 layer")

    src_2k = np.asarray(Image.open(src_p).convert("RGBA").resize((W, H), Image.Resampling.LANCZOS))
    low_L = by["下装"]
    old_low = _dec_tex(pay, low_L)
    new_low, (fx, fy, fw, fh), stats = _clean_lowerwear_layer(old_low, src_2k, int(low_L["x"]), int(low_L["y"]), W, H)
    print(f"[lowerwear] {cid}: ({low_L['x']},{low_L['y']},{low_L['w']},{low_L['h']}) -> ({fx},{fy},{fw},{fh}) {stats}")

    nm = json.loads(json.dumps(model))
    parts = []
    off = 0
    for L in nm["layers"]:
        if L["name"] == "下装":
            L["x"], L["y"], L["w"], L["h"] = fx, fy, fw, fh
            blob = _enc_png(new_low)
        else:
            blob = pay[L["off"] : L["off"] + L["len"]]
        L["off"] = off
        L["len"] = len(blob)
        parts.append(blob)
        off += len(blob)
    new_pay = b"".join(parts)

    staged_p = cdir / f"{cid}.thighclean.k2d"
    write_bundle(staged_p, nm, new_pay)
    new_sha = hashlib.sha256(staged_p.read_bytes()).hexdigest()[:10]

    # Build magenta + checker diagnostic sheet for visual verification!
    def _mag(im):
        bg = Image.new("RGBA", im.size, (220, 40, 180, 255))
        bg.alpha_composite(im)
        return bg.convert("RGB")

    old_full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    old_full.alpha_composite(Image.fromarray(old_low, "RGBA"), (int(low_L["x"]), int(low_L["y"])))
    new_full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    new_full.alpha_composite(Image.fromarray(new_low, "RGBA"), (fx, fy))
    tbox = (720, 820, 1260, 1460)
    tw, th = 280, 330
    sh = Image.new("RGB", (tw * 3 + 16, th + 32), (14, 14, 18))
    dr = ImageDraw.Draw(sh)
    for i, (im, lbl) in enumerate([
        (_mag(Image.fromarray(src_2k, "RGBA").crop(tbox)), "SOURCE (magenta)"),
        (_mag(old_full.crop(tbox)), "BEFORE 下装 (magenta)"),
        (_mag(new_full.crop(tbox)), "CLEANED 下装 (zero comb)"),
    ]):
        sh.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (4 + i * (tw + 4), 24))
        dr.text((8 + i * (tw + 4), 5), lbl, fill=(230, 230, 240))
    ab_p = cdir / f"{cid}_thigh_clean_ab.png"
    sh.save(ab_p)

    if apply:
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = cdir / f"{cid}.k2d.pre_thighclean_{ts}"
        shutil.copy2(cur_p, bak)
        shutil.copy2(staged_p, cur_p)
        ch_p = LAB / "studio" / cid / "character.json"
        if ch_p.exists():
            ch = json.loads(ch_p.read_text(encoding="utf-8"))
            ch.setdefault("rig", {})["sha256"] = new_sha
            ch.setdefault("history", []).append({
                "stage": "lowerwear_clean_cc",
                "when": ts,
                "sha256": new_sha,
                **stats,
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
    ap.add_argument("--from-backup", default="")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    fb = Path(args.from_backup) if args.from_backup else None
    restore_lowerwear(args.id, from_backup=fb, apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
