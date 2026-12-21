"""Generalized lower-body / thigh armor restoration tool (`下装`).

Detects horizontal or lateral clipping on a character's `下装` (lowerwear) layer
compared against the full-resolution `rgba.png` source artwork, expands the
layer bbox safely if needed, restores missing outer thigh/hip/armor pixels from
`rgba.png` (exact 2x registration), and softens the top hidden overlap edge.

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


def restore_lowerwear(cid: str, apply: bool = False) -> dict:
    cdir = OUT / cid
    cur_p = cdir / f"{cid}.k2d"
    src_p = cdir / "rgba.png"
    raw, jl, model = read_bundle(cur_p)
    pay = raw[8 + jl :]
    W, H = model.get("size") or [2048, 2048]
    by = {L["name"]: L for L in model["layers"]}
    if "下装" not in by:
        raise ValueError(f"{cid}: no 下装 layer")

    src_2k = np.asarray(Image.open(src_p).convert("RGBA").resize((W, H), Image.Resampling.LANCZOS))
    low_L = by["下装"]
    old_low = _dec_tex(pay, low_L)
    lx, ly, lw, lh = int(low_L["x"]), int(low_L["y"]), int(low_L["w"]), int(low_L["h"])

    # Compute current composite mask so we detect EXACT pixels missing from the entire rig
    comp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for L in model["layers"]:
        if L["name"] in ("閉じ目R", "閉じ目L", "口P2L_0", "口P2L_1", "口P2L_2", "口P2L_3"):
            continue
        im = Image.open(io.BytesIO(pay[L["off"] : L["off"] + L["len"]])).convert("RGBA")
        comp.alpha_composite(im, (int(L["x"]), int(L["y"])))
    comp_a = np.asarray(comp)[..., 3]
    src_a = src_2k[..., 3]

    # Expand search band horizontally around 下装 (to catch clipped outer thigh armor!)
    # and slightly below top waistY
    pad_x = 64
    nx0 = max(0, lx - pad_x)
    nx1 = min(W, lx + lw + pad_x)
    ny0 = ly
    ny1 = min(H, ly + lh)

    # Identify genuinely missing opaque source pixels in the lowerwear region
    miss = (src_a[ny0:ny1, nx0:nx1] > 100) & (comp_a[ny0:ny1, nx0:nx1] < 120)
    # Also find pixels where bundle RGB disagrees sharply (> 38 MAE) on outer thigh armor edges
    comp_rgb = np.asarray(comp)[ny0:ny1, nx0:nx1, :3].astype(np.float32)
    src_rgb = src_2k[ny0:ny1, nx0:nx1, :3].astype(np.float32)
    diff = np.abs(src_rgb - comp_rgb).mean(axis=2)
    # Build expanded canvas for 下装
    nw, nh = nx1 - nx0, ny1 - ny0
    new_low = np.zeros((nh, nw, 4), dtype=np.uint8)
    dx = lx - nx0
    new_low[:, dx : dx + lw, :] = old_low

    # Fill missing pixels from source rgba.png (exact 2x registration!)
    fill_mask = miss
    restored_px = int(fill_mask.sum())
    if restored_px > 0:
        src_patch = src_2k[ny0:ny1, nx0:nx1]
        new_low[fill_mask] = src_patch[fill_mask]

    # Also restore clipped semi-transparent outer thigh armor silhouette edges
    outer_diff = (src_a[ny0:ny1, nx0:nx1] > 80) & (diff > 36.0) & (new_low[..., 3] < 220)
    edge_px = int(outer_diff.sum())
    if edge_px > 0:
        src_patch = src_2k[ny0:ny1, nx0:nx1]
        new_low[outer_diff] = src_patch[outer_diff]

    # Solidify ANY semi-transparent or empty holes strictly inside existing opaque thigh/leg
    # armor where source rgba.png is solid (prevents swaying hair or background from bleeding through!)
    solid_hole = (src_a[ny0:ny1, nx0:nx1] > 210) & (new_low[..., 3] < 245) & (new_low[..., 3] > 0)
    # Also fill completely empty holes strictly BETWEEN existing opaque left/right edges of 下装
    yy_l, xx_l = np.mgrid[0:nh, 0:nw]
    inner_gap = np.zeros((nh, nw), dtype=bool)
    for row in range(nh):
        nz = np.where(new_low[row, :, 3] > 180)[0]
        if nz.size >= 2:
            inner_gap[row, nz.min() : nz.max() + 1] = True
    solid_hole = solid_hole | (inner_gap & (src_a[ny0:ny1, nx0:nx1] > 210) & (new_low[..., 3] < 245))
    solid_px = int(solid_hole.sum())
    if solid_px > 0:
        src_patch = src_2k[ny0:ny1, nx0:nx1]
        new_low[solid_hole] = src_patch[solid_hole]
        new_low[..., 3][solid_hole] = 255

    # Softly tighten crop to non-empty bbox while keeping exact canvas coords
    ys, xs = np.where(new_low[..., 3] > 8)
    if ys.size > 0:
        cx0, cx1 = int(xs.min()), int(xs.max()) + 1
        cy0, cy1 = int(ys.min()), int(ys.max()) + 1
        new_low = new_low[cy0:cy1, cx0:cx1]
        fx, fy, fw, fh = nx0 + cx0, ny0 + cy0, cx1 - cx0, cy1 - cy0
    else:
        fx, fy, fw, fh = nx0, ny0, nw, nh

    print(f"[lowerwear] {cid}: box ({lx},{ly},{lw},{lh}) -> ({fx},{fy},{fw},{fh}) restored={restored_px}px edge={edge_px}px")

    # Rebuild bundle safely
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

    staged_p = cdir / f"{cid}.thighfix.k2d"
    write_bundle(staged_p, nm, b"".join(parts))
    new_sha = hashlib.sha256(staged_p.read_bytes()).hexdigest()[:10]

    # Build before/after visual diagnostic for the thigh region
    def on_bg(arr, col=(18, 18, 24, 255)):
        im = Image.fromarray(arr, "RGBA")
        bg = Image.new("RGBA", im.size, col)
        bg.alpha_composite(im)
        return bg.convert("RGB")

    new_comp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    new_pay = b"".join(parts)
    for L in nm["layers"]:
        if L["name"] in ("閉じ目R", "閉じ目L", "口P2L_0", "口P2L_1", "口P2L_2", "口P2L_3"):
            continue
        im = Image.open(io.BytesIO(new_pay[L["off"] : L["off"] + L["len"]])).convert("RGBA")
        new_comp.alpha_composite(im, (int(L["x"]), int(L["y"])))

    tbox = (max(0, fx - 40), max(0, fy - 40), min(W, fx + fw + 40), min(H, fy + min(fh, 700)))
    tw, th = 320, 420
    sh = Image.new("RGB", (tw * 3 + 20, th + 32), (14, 14, 18))
    dr = ImageDraw.Draw(sh)
    for i, (im, lbl) in enumerate([
        (on_bg(src_2k).crop(tbox), "SOURCE rgba.png"),
        (on_bg(np.asarray(comp)).crop(tbox), "BEFORE thighs"),
        (on_bg(np.asarray(new_comp)).crop(tbox), f"AFTER (+{restored_px+edge_px}px)"),
    ]):
        sh.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (4 + i * (tw + 4), 24))
        dr.text((8 + i * (tw + 4), 5), lbl, fill=(220, 220, 235))
    ab_p = cdir / f"{cid}_thigh_fix_ab.png"
    sh.save(ab_p)

    if apply:
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = cdir / f"{cid}.k2d.pre_thighfix_{ts}"
        shutil.copy2(cur_p, bak)
        shutil.copy2(staged_p, cur_p)
        ch_p = LAB / "studio" / cid / "character.json"
        if ch_p.exists():
            ch = json.loads(ch_p.read_text(encoding="utf-8"))
            ch.setdefault("rig", {})["sha256"] = new_sha
            ch.setdefault("history", []).append({
                "stage": "lowerwear_thigh_restore",
                "when": ts,
                "sha256": new_sha,
                "restored_px": restored_px,
                "edge_px": edge_px,
            })
            ch_p.write_text(json.dumps(ch, indent=2, ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPTS / "register_stage_char.py"), "--k2d", str(cur_p), "--id", cid], check=True)
        shutil.copy2(STAGE / f"{cid}.k2d", DIST_STAGE / f"{cid}.k2d")
        shutil.copy2(STAGE / "manifest.json", DIST_STAGE / "manifest.json")
        subprocess.run([sys.executable, str(SCRIPTS / "production_sheets.py"), "--id", cid], check=True)
        subprocess.run([sys.executable, str(SCRIPTS / "render_qa.py"), "--id", cid, "--k2d", str(cur_p), "--source", str(src_p), "--json-out", str(cdir / "render_qa_thighfix.json")], check=True)
    return {"id": cid, "sha": new_sha, "restored_px": restored_px, "edge_px": edge_px, "ab": str(ab_p)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    restore_lowerwear(args.id, apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
