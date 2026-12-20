"""Restore rig textures from a higher-resolution master, guided by layer masks.

The decomposition canvas is capped at 1024 px while a K2D rig packs its textures
on a 2048 canvas: every bundle texture is therefore an upscale of a 1024-era
image.  Re-running See-through cannot recover that detail (its input fit is
still 1024), but the enhanced master has it.  This tool aligns the enhanced
front to the bundle canvas, uses each existing layer's alpha as the semantic
mask/geometry guide, and replaces only visible RGB inside that mask.  Alpha,
offsets and rig geometry are untouched.

This is a surgical texture restore, not a regeneration: no model inference, no
new layers, no pose change.  It is applied only after a measured A/B shows real
detail gain without structural drift.

Usage:
  python scripts/bundle_texture_restore.py --id claymore \
      --master "studio/claymore/views/enhanced/views/Claymore Front.png" \
      --layers face,eyes --json
  python scripts/bundle_texture_restore.py --id claymore --master ... --layers face,eyes --apply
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
OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"

FACE_LAYERS = {
    "輪郭ベース", "頬", "鼻", "白目R", "白目L", "瞳ベースR", "瞳ベースL",
    "上まぶた肌R", "上まぶた肌L", "下まつ毛R", "下まつ毛L", "上まつ毛R",
    "上まつ毛L", "眉R", "眉L",
}
EYE_LAYERS = {
    "白目R", "白目L", "瞳ベースR", "瞳ベースL", "上まぶた肌R", "上まぶた肌L",
    "下まつ毛R", "下まつ毛L", "上まつ毛R", "上まつ毛L",
}


def alpha_bbox(rgba: np.ndarray, thr: int = 8) -> list[int] | None:
    ys, xs = np.where(rgba[:, :, 3] > thr)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def bbox_affine(src_bbox, dst_bbox) -> np.ndarray:
    """Uniform-scale + centre alignment from one alpha bbox to another."""
    sx0, sy0, sx1, sy1 = [float(v) for v in src_bbox]
    dx0, dy0, dx1, dy1 = [float(v) for v in dst_bbox]
    sw, sh = max(1.0, sx1 - sx0), max(1.0, sy1 - sy0)
    dw, dh = max(1.0, dx1 - dx0), max(1.0, dy1 - dy0)
    s = min(dw / sw, dh / sh)
    tx = (dx0 + dx1) / 2 - s * (sx0 + sx1) / 2
    ty = (dy0 + dy1) / 2 - s * (sy0 + sy1) / 2
    return np.array([[s, 0, tx], [0, s, ty]], np.float32)


def skin_bbox(rgba: np.ndarray, alpha_min: int = 200) -> list[int] | None:
    """Largest warm-skin connected component (the face), as an xyxy bbox.

    Warm means R - B > 12 with a bright red channel; this is measured on the
    artwork (silver hair is neutral, armour is darker).  The largest component
    is used so stray warm highlights cannot move the anchor.
    """
    rgb = rgba[..., :3].astype(np.int16)
    warm = (((rgb[..., 0] - rgb[..., 2]) > 12) & (rgb[..., 0] > 150)
            & (rgba[..., 3] > alpha_min)).astype(np.uint8)
    if warm.sum() < 100:
        return None
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(warm, 8)
    if n < 2:
        return None
    best = max(range(1, n), key=lambda i: stats[i, 4])
    x, y, w, h = (int(v) for v in stats[best, :4])
    return [x, y, x + w, y + h]


def face_anchored_affine(master: np.ndarray, face_tex: np.ndarray,
                         face_xy: tuple[int, int], geom_bbox,
                         master_bbox) -> tuple[np.ndarray, str]:
    """Master->bundle affine anchored on the face skin, not on bbox centring.

    The rig bbox is asymmetric (hair and arms extend further on one side), so
    centring the master in it shifts the mapping by hundreds of pixels.  The
    face skin bbox is symmetric and measurable in both images; the height ratio
    of the two figures agrees with it (measured 1.22 vs 1.218 on Claymore).
    Falls back to bbox centring when either face cannot be measured.
    """
    base = bbox_affine(master_bbox, geom_bbox)
    mb = skin_bbox(master)
    fb = skin_bbox(face_tex)
    if mb is None or fb is None:
        return base, "bbox"
    ms = np.median([(mb[2] - mb[0]) / max(1.0, fb[2] - fb[0]),
                    (mb[3] - mb[1]) / max(1.0, fb[3] - fb[1])])
    s = float(1.0 / ms)  # master is smaller than the bundle: scale it up
    if not (0.4 <= s / max(base[0, 0], 1e-6) <= 2.5):
        return base, "bbox (face ratio implausible)"
    tx = face_xy[0] + fb[0] - mb[0] * s
    ty = face_xy[1] + fb[1] - mb[1] * s
    return np.array([[s, 0, tx], [0, s, ty]], np.float32), "face"


def warp_rgba(rgba: np.ndarray, M: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Warp RGBA to a canvas in premultiplied space (no coloured transparent fringe)."""
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32) * a
    w, h = size
    rgb = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LANCZOS4,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    al = cv2.warpAffine(rgba[..., 3], M, (w, h), flags=cv2.INTER_LANCZOS4,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    af = (al.astype(np.float32) / 255.0)[..., None]
    return np.dstack([np.clip(rgb / np.maximum(af, 1e-3), 0, 255), al]).astype(np.uint8)


def layer_texture(model: dict, payload: bytes, idx: int) -> np.ndarray:
    L = model["layers"][idx]
    return np.asarray(Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")).copy()


def _detail(rgb: np.ndarray, mask: np.ndarray) -> float:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    d = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    return float(d[mask].mean()) if mask.any() else 0.0


def _ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    m1, m2 = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - m1 * m1
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - m2 * m2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - m1 * m2
    smap = ((2 * m1 * m2 + c1) * (2 * s12 + c2)) / ((m1 * m1 + m2 * m2 + c1) * (s1 + s2 + c2))
    return float(smap[mask].mean()) if mask.any() else 0.0


def restore_texture(tex: np.ndarray, aligned: np.ndarray, x: int, y: int,
                    min_alpha: int = 32, edge_guard: int = 1) -> tuple[np.ndarray, dict]:
    """Replace RGB inside a layer's alpha mask with aligned master pixels."""
    h, w = tex.shape[:2]
    reg = aligned[y:y + h, x:x + w]
    if reg.shape[:2] != (h, w):
        raise ValueError("aligned master is smaller than the layer region")
    mask = tex[..., 3] > min_alpha
    if edge_guard > 0 and mask.any():
        er = cv2.erode(mask.astype(np.uint8), np.ones((edge_guard * 2 + 1,) * 2, np.uint8)) > 0
        mask = er | (mask & (tex[..., 3] > 200))
    mask &= reg[..., 3] > 20
    out = tex.copy()
    if mask.any():
        a = (tex[..., 3:4].astype(np.float32) / 255.0)
        blend = np.clip(a * 1.0, 0, 1)
        rgb = (tex[..., :3].astype(np.float32) * (1 - blend)
               + reg[..., :3].astype(np.float32) * blend)
        out[..., :3] = np.where(mask[..., None], np.clip(rgb, 0, 255), tex[..., :3]).astype(np.uint8)
    g0 = cv2.cvtColor(tex[..., :3], cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(out[..., :3], cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(reg[..., :3], cv2.COLOR_RGB2GRAY)
    lab0 = cv2.cvtColor(tex[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    lab1 = cv2.cvtColor(out[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    rep = {
        "texture_size": [w, h], "canvas_xy": [x, y],
        "mask_px": int(mask.sum()), "mask_frac": round(float(mask.sum() / max(1, (tex[..., 3] > 20).sum())), 4),
        "detail_before": round(_detail(tex[..., :3], mask), 3),
        "detail_after": round(_detail(out[..., :3], mask), 3),
        "detail_gain": round(_detail(out[..., :3], mask) / max(1e-6, _detail(tex[..., :3], mask)), 3),
        "ssim_vs_original": round(_ssim(g0, g1, mask), 4),
        # identity is the master's structure, not the defective original texture
        "ssim_vs_master": round(_ssim(g1, gr, mask), 4),
        "lab_mae_vs_master": round(float(np.abs(lab0[mask] - lab1[mask]).mean()), 3) if mask.any() else None,
    }
    # A flat/defective original may legitimately differ from the master; accept a
    # lower structure score only when the source layer had little detail to lose.
    # Already-detailed layers need strong agreement before they are replaced.
    identity_ok = (rep["ssim_vs_master"] >= 0.80
                   or (rep["detail_before"] < 8.0 and rep["ssim_vs_master"] >= 0.60))
    rep["meaningful"] = bool(rep["mask_px"] >= 40 and rep["detail_gain"] >= 1.10
                            and identity_ok)
    return out, rep


def select_layers(model: dict, group: str) -> list[int]:
    if group == "all-face":
        want = FACE_LAYERS
    elif group == "eyes":
        want = EYE_LAYERS
    elif group == "face":
        want = FACE_LAYERS - EYE_LAYERS
    else:
        raise ValueError(group)
    return [i for i, L in enumerate(model["layers"]) if L.get("name") in want]


def restore_bundle(cid: str, master: Path, groups: list[str], apply: bool = False,
                   min_alpha: int = 32, out_dir: Path | None = None) -> dict:
    from k2d_bundle import patch_bundle, read_bundle
    char = OUT / cid
    k2d = char / f"{cid}.k2d"
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    W, H = model.get("size") or [2048, 2048]
    src = np.asarray(Image.open(master).convert("RGBA"))
    # geometry guide: the union of the rig's own layers on its canvas
    geom = np.zeros((H, W, 4), np.uint8)
    for L in model["layers"]:
        if L.get("hidden"):
            continue
        t = layer_texture(model, payload, model["layers"].index(L))
        x, y = int(L.get("x", 0)), int(L.get("y", 0))
        h, w = min(t.shape[0], H - y), min(t.shape[1], W - x)
        if h > 0 and w > 0:
            sub = geom[y:y + h, x:x + w]
            a = np.maximum(sub[..., 3], t[:h, :w, 3])
            geom[y:y + h, x:x + w, 3] = a
    sb, gb = alpha_bbox(src), alpha_bbox(geom)
    if sb is None or gb is None:
        return {"error": "empty master or rig geometry"}
    face_idx = next((i for i, L in enumerate(model["layers"])
                     if L.get("name") == "輪郭ベース"), None)
    if face_idx is not None:
        FL = model["layers"][face_idx]
        face_tex = layer_texture(model, payload, face_idx)
        M, anchor = face_anchored_affine(src, face_tex,
                                         (int(FL.get("x", 0)), int(FL.get("y", 0))), gb, sb)
    else:
        M, anchor = bbox_affine(sb, gb), "bbox (no face layer)"
    aligned = warp_rgba(src, M, (W, H))
    stage = out_dir or (char / "texture_restore" / time.strftime("stage_%Y%m%d_%H%M%S"))
    stage.mkdir(parents=True, exist_ok=True)
    Image.fromarray(aligned).save(stage / "aligned_master.png")
    doc = {"schema": "knight_texture_restore/1", "id": cid, "master": str(master),
           "master_sha256": hashlib.sha256(Path(master).read_bytes()).hexdigest()[:10],
           "bundle_size": [W, H], "source_bbox": sb, "rig_bbox": gb,
           "affine": M.tolist(), "anchor": anchor, "groups": groups, "layers": {},
           "applied": False, "staged": str(stage)}
    patched: dict[int, Path] = {}
    for g in groups:
        for i in select_layers(model, g):
            L = model["layers"][i]
            tex = layer_texture(model, payload, i)
            out, rep = restore_texture(tex, aligned, int(L.get("x", 0)), int(L.get("y", 0)),
                                       min_alpha=min_alpha)
            rep.update({"idx": i, "name": L.get("name"), "path": L.get("path")})
            doc["layers"][f"{i}:{L.get('name')}"] = rep
            if rep["mask_px"] >= 40:
                before = stage / f"{i:02d}_before.png"
                after = stage / f"{i:02d}_after.png"
                Image.fromarray(tex).save(before)
                Image.fromarray(out).save(after)
                if rep["meaningful"]:
                    patched[i] = after
    doc["patched"] = sorted(patched)
    doc["summary"] = {
        "layers_measured": len(doc["layers"]),
        "layers_meaningful": len(patched),
        "mean_detail_gain": round(float(np.mean([v["detail_gain"] for v in doc["layers"].values()
                                                if v["mask_px"] >= 40])), 3),
    }
    if apply and patched:
        staged = char / f"{cid}.texturerestore.k2d"
        patch_bundle(k2d, patched, staged)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bak = k2d.with_name(f"{cid}.k2d.pre_texturerestore_{stamp}")
        shutil.copy2(k2d, bak)
        shutil.copy2(staged, k2d)
        sha = hashlib.sha256(k2d.read_bytes()).hexdigest()[:10]
        mp = STUDIO / cid / "character.json"
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            m.setdefault("rig", {})["sha256"] = sha
            m.setdefault("history", []).append(
                {"stage": "texture_restore", "when": stamp, "sha256": sha,
                 "layers": sorted(k2d_layer_name(model, i) for i in patched),
                 "master": str(master)})
            mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        except (OSError, ValueError):
            pass
        doc.update({"applied": True, "backup": str(bak), "sha256": sha})
    (stage / "report.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def k2d_layer_name(model: dict, idx: int) -> str:
    return str(model["layers"][idx].get("name"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--layers", default="face,eyes",
                    help="comma groups: face, eyes, all-face")
    ap.add_argument("--min-alpha", type=int, default=32)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    groups = [g.strip() for g in a.layers.split(",") if g.strip()]
    rep = restore_bundle(a.id, Path(a.master), groups, apply=a.apply, min_alpha=a.min_alpha)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(f"[restore] {a.id}: {rep.get('summary')} applied={rep.get('applied')} "
              f"stage={rep.get('staged')}")
    return 0 if not rep.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
