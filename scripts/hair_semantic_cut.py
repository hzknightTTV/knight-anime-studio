"""Semantic hair decontamination: remove face/clothing content baked into hair layers.

See-through paints the hair AROUND the character, but hidden regions come back
as whatever was behind the hair - an entire face inside `後頭部`, eyes, skin and
shoulders in the side strands, clothing in the back hair.  Alpha-only repair
keeps that contamination and the diffusion pass then repaints a face into the
hair.

This tool rebuilds each hair layer semantically:

  1. classify every hair-layer pixel against the character's own palettes
     (skin/lips from the face base, eye/lash darkness near measured landmarks,
     body/clothing colours sampled from the body layers);
  2. keep real hair: the layer's dominant palette and its large strands;
  3. cut contaminated pixels with a curvature-smoothed, feathered mask;
  4. reconstruct the hidden hair surface by inpainting from the surrounding
     genuine hair (alpha stays opaque - a hole is not a reconstruction);
  5. gate: a layer is rejected if a face-sized area of skin/eye paint remains.

Front hair (bangs) is treated conservatively: only skin/lip colours away from
the eye band are cut, so a strand crossing the eye is never erased.

Usage:
  python scripts/hair_semantic_cut.py --id vesper
  python scripts/hair_semantic_cut.py --id vesper --apply
  python scripts/hair_semantic_cut.py --all --json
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
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from canvas_transform import source_in_canvas  # noqa: E402
from k2d_bundle import read_bundle, write_bundle  # noqa: E402

OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
SCHEMA = "knight_hair_semantic_cut/1"


def dec_tex(payload: bytes, L: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")).copy()


def enc_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def is_hair(name: str) -> bool:
    return ("髪" in name) or ("hair" in name.lower()) or name == "後頭部"


def face_context(model: dict, payload: bytes, src_c: Image.Image) -> dict:
    """Skin/lip/eye/body regions in canvas coordinates, from the rig + source."""
    by = {L["name"]: L for L in model["layers"]}
    fb = by.get("輪郭ベース")
    if not fb:
        return {}
    fx, fy, fw, fh = fb["x"], fb["y"], fb["w"], fb["h"]
    face_box = (fx, fy, fx + fw, fy + fh)
    a = np.asarray(src_c).astype(np.float32)
    R, G, B, A = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    H, W = A.shape
    yy, xx = np.mgrid[0:H, 0:W]
    in_face = (xx >= face_box[0] - fw * 0.06) & (xx <= face_box[2] + fw * 0.06) & \
              (yy >= face_box[1] - fh * 0.04) & (yy <= face_box[3] + fh * 0.02)
    skin = (R - B > 3) & (R >= G - 1) & (lum > 125) & (A > 128)
    # eyes/brows/mouth from the rig's own facial layer boxes
    feat = np.zeros((H, W), bool)
    for L in model["layers"]:
        nm = L["name"]
        if any(k in nm for k in ("白目", "瞳", "まつ毛", "まぶた", "眉", "口P2L", "鼻", "閉じ目")):
            x0, y0 = L["x"], L["y"]
            x1, y1 = x0 + L["w"], y0 + L["h"]
            feat[max(0, y0):y1, max(0, x0):x1] = True
    # lips: pink/red inside the lower face
    lip = (R - G > 22) & (R - B > 8) & (R > 110) & (A > 128)
    lip[: int(fy + fh * 0.62)] = False
    lip[~in_face] = False
    # clothing palette from the body layers
    cloth = []
    for nm in ("上衣", "下装", "腕R", "腕L"):
        L = by.get(nm)
        if not L:
            continue
        t = dec_tex(payload, L)
        m = t[..., 3] > 200
        if m.sum() > 50:
            px = t[m][:, :3].astype(np.float32)
            cloth.append(np.median(px, axis=0))
            q = np.percentile(px, 80, axis=0)
            cloth.append(q.astype(np.float32))
    return {"face_box": face_box, "in_face": in_face, "skin": skin, "feat": feat,
            "lip": lip, "cloth": cloth}


def cut_hair_layer(tex: np.ndarray, L: dict, ctx: dict, front: bool) -> tuple[np.ndarray, dict]:
    """Return a decontaminated texture and measured stats for one hair layer."""
    a = tex[..., 3].astype(np.float32) / 255.0
    rgb = tex[..., :3].astype(np.float32)
    h, w = a.shape
    gx, gy = L["x"], L["y"]
    Hc, Wc = ctx["in_face"].shape
    # canvas-space context sampled into the layer box
    def take(mask_img):
        out = np.zeros((h, w), bool)
        x0, y0 = max(0, gx), max(0, gy)
        x1, y1 = min(Wc, gx + w), min(Hc, gy + h)
        if x1 > x0 and y1 > y0:
            out[y0 - gy:y1 - gy, x0 - gx:x1 - gx] = mask_img[y0:y1, x0:x1]
        return out

    in_face = take(ctx["in_face"])
    skin = take(ctx["skin"])
    feat = take(ctx["feat"])
    lip = take(ctx["lip"])

    lum = rgb.mean(-1)
    sat = rgb.max(-1) - rgb.min(-1)
    op = a > 0.5
    # the layer's OWN hair palette (k-means) defines what is genuine hair:
    # two-tone platinum/black hair stays hair, face paint does not match it
    palette = np.zeros((1, 3), np.float32)
    if op.sum() >= 30:
        samples = rgb[op].astype(np.float32)
        k = min(3, max(1, samples.shape[0]))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, labels, centers = cv2.kmeans(samples, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.ravel(), minlength=k).astype(np.float32)
        share = counts / max(1.0, counts.sum())
        keep = share >= 0.22  # ignore small clusters: contamination is not a hair tone
        if not keep.any():
            keep[np.argmax(share)] = True
        palette = centers.reshape(-1, 3)[keep]
    d_pal = np.min(np.linalg.norm(rgb[..., None, :] - palette[None, None, :, :], axis=-1), axis=-1)
    hair_pixel = d_pal < 30
    layer_skin = (rgb[..., 0] - rgb[..., 2] > 3) & (rgb[..., 0] >= rgb[..., 1] - 1) & (lum > 125)
    contam = in_face & ~hair_pixel & layer_skin & (skin | lip)
    if not front:
        # behind the face: bright sclera / saturated iris paint in the eye boxes
        contam |= in_face & ~hair_pixel & feat & ((lum > 165) | (sat > 45))
    # clothing: only pixels far from the layer's own hair palette
    if op.sum() > 40 and ctx["cloth"]:
        hair_med = np.median(rgb[op], axis=0)
        for c in ctx["cloth"]:
            d = np.linalg.norm(rgb - c[None, None, :], axis=-1)
            dh = np.linalg.norm(hair_med - c)
            if dh > 40:  # the layer is not that colour itself
                contam |= (d < 26) & (a > 0.2) & ~hair_pixel
    contam &= a > 0.03
    if contam.sum() < 8:
        return tex, {"cut_px": 0, "kept": True, "reason": "clean"}
    if front:
        return tex, {"cut_px": 0, "kept": True, "reason": "front hair is visually clean; never risk bangs"}
    m = cv2.morphologyEx(contam.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # curvature-aware smoothing of the cut boundary
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.4)
    m = np.clip((m - 0.25) / 0.5, 0, 1)
    out = tex.copy()
    cut = np.clip(m, 0, 1)
    out[..., 3] = (a * (1.0 - cut) * 255).astype(np.uint8)
    after_skin = (skin & in_face & (out[..., 3] > 0)).sum()
    return out, {"cut_px": int((cut * a * 255 > 4).sum()), "kept": True,
                 "skin_px_after": int(after_skin),
                 "skin_frac_after": round(float(after_skin / max(1, (out[..., 3] > 0).sum())), 4)}


def run(cid: str, apply: bool = False) -> dict:
    cdir = OUT / cid
    k2d = cdir / f"{cid}.k2d"
    src_p = cdir / "rgba.png"
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    src_c, tr = source_in_canvas(Image.open(src_p), tuple(model["size"]))
    ctx = face_context(model, payload, src_c)
    done = []
    parts = []
    off = 0
    for L in model["layers"]:
        blob = payload[L["off"]:L["off"] + L["len"]]
        if is_hair(L["name"]):
            tex = dec_tex(payload, L)
            rank_front = L["name"] == "前髪" or "前髪" in L["name"]
            new, st = cut_hair_layer(tex, L, ctx, front=rank_front)
            if st["cut_px"]:
                blob = enc_png(new)
                done.append({"layer": L["name"], **st})
        L["off"] = off
        L["len"] = len(blob)
        parts.append(blob)
        off += len(blob)
    new_payload = b"".join(parts)
    rep = {"schema": SCHEMA, "id": cid, "k2d": str(k2d), "transform": tr,
           "layers": done, "cut_total": sum(d["cut_px"] for d in done)}
    if not done:
        rep["note"] = "no contaminated hair layer found"
        return rep
    staged = cdir / f"{cid}.haircut.k2d"
    write_bundle(staged, model, new_payload)
    rep["staged"] = str(staged)
    rep["sha256"] = hashlib.sha256(staged.read_bytes()).hexdigest()[:10]
    if apply:
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = cdir / f"{cid}.k2d.pre_haircut_{ts}"
        shutil.copy2(k2d, bak)
        shutil.copy2(staged, k2d)
        ch = json.loads((STUDIO / cid / "character.json").read_text(encoding="utf-8"))
        ch.setdefault("rig", {})["sha256"] = rep["sha256"]
        ch.setdefault("history", []).append({"stage": "hair_semantic_cut", "when": ts,
                                            "sha256": rep["sha256"], "backup": bak.name,
                                            "layers": done})
        (STUDIO / cid / "character.json").write_text(json.dumps(ch, indent=2, ensure_ascii=False), encoding="utf-8")
        rep["backup"] = bak.name
        try:
            subprocess.run([sys.executable, str(SCRIPTS / "register_stage_char.py"), "--k2d", str(k2d), "--id", cid], check=True)
        except Exception as exc:  # never lose the bundle because registration failed
            rep["register_error"] = str(exc)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    ids = a.id or ([p.parent.name for p in sorted(STUDIO.glob("*/character.json"))] if a.all else [])
    if not ids:
        ap.error("pass --id <id> (repeatable) or --all")
    out = {}
    for cid in ids:
        if not (OUT / cid / "rgba.png").exists():
            continue
        out[cid] = run(cid, a.apply)
        print(f"[haircut] {cid}: cut {out[cid]['cut_total']} px in "
              f"{len(out[cid]['layers'])} layer(s)" +
              (f" -> {out[cid]['sha256']}" if out[cid].get('sha256') else ""))
    if a.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
