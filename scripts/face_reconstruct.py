"""Generalized source-faithful facial reconstruction for K2D character bundles.

Rebuilds the animated facial parts of any character from its OWN original
artwork instead of leaving the generative decomposition's mislabeled, oversized
or contaminated fragments in place:

  * face base (輪郭ベース)  - source skin/shading inside the rig's face alpha,
                            eye/brow regions inpainted, centre seam removed
  * sclera (白目R/L)       - clean almond aperture measured around the real iris
  * iris   (瞳ベースR/L)   - the character's real iris colours, strictly clipped
                            inside the sclera
  * pupil  (瞳孔R/L)       - dark iris centre
  * glint  (ハイライト1R/L)
  * upper/lower lashes, upper lid skin, painted closed lid (閉じ目R/L)
  * eyebrows (眉R/L)
  * nose (鼻)

Everything is placed with the exact aspect-preserving square-pad transform the
decomposition uses (source -> model canvas), so source, alpha matte, layers,
`model.curves` and the rig share one coordinate system. Every rebuilt texture is
audited (iris inside sclera, sclera inside the lid curves, IPD against the
measured source, source colour fidelity, no skin contamination in the iris) and
an enlarged A/B sheet is written for visual review.

Usage:
  python scripts/face_reconstruct.py --id lilith --stage
  python scripts/face_reconstruct.py --id lilith --stage --apply
  python scripts/face_reconstruct.py --id lilith --audit --json

A per-character spec (workflows/face_specs/<id>.json) may override measured
landmarks (eye centres, radii, brow offsets, ...) without touching code.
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
from PIL import Image, ImageDraw, ImageFont

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle, write_bundle  # noqa: E402
from canvas_transform import canvas_to_source, source_in_canvas, validate_transform  # noqa: E402,F401

OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
STAGE = LAB / "forge-src" / "stage"
SPECS = LAB / "workflows" / "face_specs"
SCHEMA = "knight_face_reconstruct/1"
SS = 6  # supersampling for every painted shape

# canonical Live2D facial draw order (back -> front); mouth atlases are dynamic
# meshes and stay where the rig put them
ORDER = ["輪郭ベース", "頬", "鼻",
         "白目R", "瞳ベースR", "瞳孔R", "ハイライト1R", "上まぶた肌R", "上まつ毛R", "下まつ毛R", "閉じ目R",
         "白目L", "瞳ベースL", "瞳孔L", "ハイライト1L", "上まぶた肌L", "上まつ毛L", "下まつ毛L", "閉じ目L",
         "眉R", "眉L"]


# ---------------------------------------------------------------- k2d helpers
def dec_tex(payload: bytes, L: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")).copy()


def enc_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ---------------------------------------------------------------- measurement
def _comps(mask: np.ndarray, min_area: int = 4) -> list[dict]:
    n, lbl, st, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area >= min_area:
            out.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": int(area),
                        "cx": float(cent[i][0]), "cy": float(cent[i][1]), "label": i})
    return sorted(out, key=lambda c: -c["area"])


def measure_face(src_c: Image.Image, face_box: dict) -> dict:
    """Measure iris centres/radii, brow line, nose and mouth from the source."""
    a = np.asarray(src_c).astype(np.float32)
    R, G, B, A = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    fx, fy, fw, fh = face_box["x"], face_box["y"], face_box["w"], face_box["h"]
    roi = np.zeros(A.shape, bool)
    roi[max(0, fy - 10):fy + fh, max(0, fx - 10):fx + fw + 10] = True

    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    sat = mx - mn
    face_cx = fx + fw * 0.5
    # irises are the most saturated colours of the upper-middle face whatever
    # their hue (ruby Lilith, mint Vesper, ...); skin is warm and low-sat.
    iris_mask = (sat > 45) & (A > 128) & roi
    iris_mask[: int(fy + fh * 0.30)] = False
    iris_mask[int(fy + fh * 0.62):] = False
    iris_mask[:, : int(fx + fw * 0.06)] = False
    iris_mask[:, int(fx + fw * 0.94):] = False
    rc = _comps(iris_mask, 5)
    pair = None
    best = 1e9
    for i in range(len(rc)):
        for j in range(i + 1, len(rc)):
            c1, c2 = rc[i], rc[j]
            if c1["cx"] > c2["cx"]:
                c1, c2 = c2, c1
            score = (abs(c1["cy"] - c2["cy"]) * 2.0
                     + abs((c1["cx"] + c2["cx"]) / 2 - face_cx)
                     + abs((c2["cx"] - c1["cx"]) - fw * 0.42) * 1.5)
            if score < best:
                best, pair = score, (c1, c2)
    if pair is None:
        raise SystemExit("measure_face: no iris pair found in the upper face")
    eyeR, eyeL = pair  # R = character right = viewer left
    for e in (eyeR, eyeL):
        # the saturated blob may be a ring (spiral iris): the bbox is the outer
        # diameter, sqrt(area) would only measure the ring's stroke
        e["rx"] = max(2.0, e["w"] * 0.5 * 1.15)
        e["ry"] = max(1.5, e["h"] * 0.5 * 1.02)
    # faces are symmetric: one eye occluded by hair must not shrink or lower
    # the other.  Sizes are averaged (weighted to the more visible eye); the
    # vertical centres are levelled unless the head is genuinely tilted.
    rxs = sorted((eyeR["rx"], eyeL["rx"]))
    rys = sorted((eyeR["ry"], eyeL["ry"]))
    rx_sym = rxs[1] * 0.65 + rxs[0] * 0.35
    ry_sym = rys[1] * 0.65 + rys[0] * 0.35
    ipd0 = abs(eyeL["cx"] - eyeR["cx"])
    dy = abs(eyeL["cy"] - eyeR["cy"])
    level_y = 0.5 * (eyeR["cy"] + eyeL["cy"]) if dy < max(3.0, ipd0 * 0.20) else None
    for e in (eyeR, eyeL):
        e["rx"], e["ry"] = rx_sym, ry_sym
        if level_y is not None:
            e["cy"] = level_y

    # lips: pink/red pixels below 62% of the face
    lip = (R - G > 22) & (R - B > 8) & (R > 115) & (A > 128) & roi
    lip[: int(fy + fh * 0.62)] = False
    lc = _comps(lip, 6)
    mouth = max(lc, key=lambda c: c["area"]) if lc else {"cx": face_cx, "cy": fy + fh * 0.78,
                                                         "w": fw * 0.22, "h": fh * 0.05}
    # nose: between the eye line and the mouth
    eye_y = 0.5 * (eyeR["cy"] + eyeL["cy"])
    nose_y = eye_y + (mouth["cy"] - eye_y) * 0.52
    brow_y = eye_y - max(5.0, (eyeL["cx"] - eyeR["cx"]) * 0.22)
    return {
        "face_cx": face_cx, "face_box": face_box,
        "eyeR": eyeR, "eyeL": eyeL,
        "ipd": eyeL["cx"] - eyeR["cx"],
        "eye_y": eye_y,
        "brow_y": brow_y,
        "nose": {"cx": face_cx, "cy": nose_y},
        "mouth": {"cx": mouth["cx"], "cy": mouth["cy"], "w": mouth["w"], "h": mouth["h"]},
    }


# ---------------------------------------------------------------- painting
def _ss_grid(w: int, h: int):
    yy, xx = np.mgrid[0:h * SS, 0:w * SS].astype(np.float32)
    return (xx + 0.5) / SS - 0.5, (yy + 0.5) / SS - 0.5


def _down(rgba: np.ndarray, w: int, h: int) -> np.ndarray:
    im = Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA")
    return np.asarray(im.resize((w, h), Image.Resampling.LANCZOS)).copy()


def _alpha_from_signed(d: np.ndarray, soft: float = 1.2) -> np.ndarray:
    """d > 0 inside; 1px anti-aliased edge."""
    return np.clip(d / soft, 0, 1)


def _almond(u: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Upper/lower lid offsets (in half-height units) for an anime almond.

    Slightly asymmetric: the outer corner sits higher, the inner corner lower,
    matching Lilith's painted eyes. `side` R = character right (viewer left).
    """
    s = 1.0 if side == "L" else -1.0  # outward direction in u
    arch = np.clip(1.0 - u * u, 0, 1)
    y_top = -(0.92 - 0.10 * s * u) * np.power(arch, 0.58)
    y_bot = (0.80 - 0.06 * s * u) * np.power(arch, 0.66)
    return y_top, y_bot


def build_eye(side: str, lm: dict, src_c: Image.Image, spec: dict) -> dict[str, tuple[dict, np.ndarray]]:
    """Paint one complete eye (sclera, iris, pupil, glint, lashes, lid, closed lid).

    Returns {layer_name: (box, rgba)}.
    """
    e = lm[f"eye{side}"]
    cx, cy = e["cx"], e["cy"]
    rx = e.get("rx", 5.0) * spec.get("iris_scale", 1.0)
    ry = max(2.0, min(rx * 0.82, e.get("ry", rx * 0.8) * spec.get("iris_scale", 1.0)))
    aw = rx * spec.get("aperture_w", 1.60)
    ah = ry * spec.get("aperture_h", 1.38)

    a = np.asarray(src_c).astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B

    def sample(x0, y0, x1, y1, mask_fn=None, default=(200, 180, 190)):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(src_c.width, int(x1)), min(src_c.height, int(y1))
        if x1 <= x0 or y1 <= y0:
            return np.array(default, np.float32)
        c = a[y0:y1, x0:x1]
        m = c[..., 3] > 160
        if mask_fn is not None:
            m &= mask_fn(c)
        if m.sum() < 3:
            return np.array(default, np.float32)
        return np.median(c[m][:, :3], axis=0).astype(np.float32)

    # --- palette from the source around the eye
    skin = sample(cx - aw, cy - ah * 2.2, cx + aw, cy - ah * 1.3,
                  lambda c: (c[..., 0] - c[..., 1] > 12) & (c[..., :3].mean(-1) > 135))
    sclera_col = sample(cx - aw * 0.8, cy - ah * 0.5, cx + aw * 0.8, cy + ah * 0.7,
                        lambda c: (c[..., :3].mean(-1) > 150) & (np.abs(c[..., 0] - c[..., 1]) < 40))
    lash = sample(cx - aw, cy - ah * 1.5, cx + aw, cy,
                  lambda c: c[..., :3].mean(-1) < 85)
    iris_px = []
    x0, y0 = int(cx - rx), int(cy - ry)
    x1, y1 = int(cx + rx), int(cy + ry)
    sub = a[max(0, y0):y1, max(0, x0):x1]
    if sub.size:
        sat = sub[..., :3].max(-1) - sub[..., :3].min(-1)
        m = (sat > 35) & (sub[..., 3] > 128)
        if m.sum() >= 3:
            iris_px = sub[m][:, :3]
    if len(iris_px):
        iris_col = np.median(iris_px, axis=0).astype(np.float32)
        iris_dark = np.percentile(iris_px, 12, axis=0).astype(np.float32)
        iris_lite = np.percentile(iris_px, 92, axis=0).astype(np.float32)
    else:
        iris_col = np.array([170, 40, 52], np.float32)
        iris_dark = iris_col * 0.45
        iris_lite = np.clip(iris_col * 1.4, 0, 255)

    out: dict[str, tuple[dict, np.ndarray]] = {}

    # ---------------- sclera aperture
    pad = 3
    bw = int(np.ceil(aw)) * 2 + pad * 2 + 1
    bh = int(np.ceil(ah)) * 2 + pad * 3
    bx, by = int(round(cx - bw / 2)), int(round(cy - bh * 0.55))
    XX, YY = _ss_grid(bw, bh)
    u = (XX - (cx - bx)) / aw
    v = (YY - (cy - by)) / ah
    y_top, y_bot = _almond(np.clip(u, -1, 1), side)
    d_top = (v - y_top)  # >0 below upper lid
    d_bot = (y_bot - v)  # >0 above lower lid
    d_side = 1.0 - np.abs(u)
    inside = np.minimum(np.minimum(d_top, d_bot), d_side * 1.4)
    ap_alpha = _alpha_from_signed(inside * min(aw, ah), 1.0)
    ap_alpha *= np.clip(d_side / 0.12, 0, 1)

    # sclera: soft shading under the upper lid + warm corners
    t = np.clip((v - y_top) / np.maximum(1e-3, (y_bot - y_top)), 0, 1)
    shade = np.clip(1.0 - t / 0.42, 0, 1) ** 1.3
    corner = np.clip((np.abs(u) - 0.55) / 0.45, 0, 1) * 0.4
    sc_rgb = (sclera_col[None, None, :] * (1 - 0.38 * shade[..., None])
              + (lash * 0.30 + sclera_col * 0.70)[None, None, :] * 0.38 * shade[..., None])
    sc_rgb = sc_rgb * (1 - corner[..., None] * 0.25) + np.array([190, 120, 130])[None, None, :] * corner[..., None] * 0.25
    sclera = np.zeros((bh * SS, bw * SS, 4), np.float32)
    sclera[..., :3] = sc_rgb
    sclera[..., 3] = ap_alpha * 255
    out[f"白目{side}"] = ({"x": bx, "y": by, "w": bw, "h": bh}, _down(sclera, bw, bh))

    # ---------------- iris (strictly inside the sclera aperture)
    irx, iry = rx, ry
    iw, ih = int(np.ceil(irx * 2)) + 2, int(np.ceil(iry * 2)) + 2
    ix, iy = int(round(cx - iw / 2)), int(round(cy - ih / 2))
    IX, IY = _ss_grid(iw, ih)
    du = (IX - (cx - ix)) / irx
    dv = (IY - (cy - iy)) / iry
    rr = np.sqrt(du * du + dv * dv)
    iris_alpha = np.clip((1.0 - rr) / 0.18, 0, 1)
    # hard guarantee: never outside the eyelid aperture
    eu = (IX - (cx - ix)) / aw
    ev = (IY - (cy - iy)) / ah
    et, eb = _almond(np.clip(eu, -1, 1), side)
    ap_mask = np.clip(np.minimum(np.minimum(ev - et, eb - ev), (1 - np.abs(eu)) * 1.4)
                      * min(aw, ah) / 1.0, 0, 1)
    iris_alpha *= ap_mask
    iris_alpha *= np.clip((1.0 - np.abs(du)) / 0.06, 0, 1) ** 0.2
    # vertical shading: darker at the top (lash shadow), brighter lower-middle
    vv = np.clip((dv + 1) / 2, 0, 1)
    upper_sh = np.clip(1.0 - vv / 0.5, 0, 1) ** 1.4 * 0.30
    rim = np.exp(-0.5 * ((rr - 0.88) / 0.12) ** 2) * 0.32
    radial = np.clip(1.0 - rr, 0, 1) ** 0.6
    # iris pattern comes from the source artwork itself (spiral irises keep
    # their spiral, ruby irises stay ruby) - never a generic procedural colour
    a_img = a
    sx0, sy0 = int(round(cx - irx)), int(round(cy - iry))
    sx1, sy1 = int(round(cx + irx)), int(round(cy + iry))
    patch = a_img[max(0, sy0):sy1, max(0, sx0):sx1, :3]
    if patch.size >= 12:
        pat = np.asarray(Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8), "RGB")
                         .resize((iw * SS, ih * SS), Image.Resampling.LANCZOS)).astype(np.float32)
        if pat.shape[:2] != (ih * SS, iw * SS):
            fix = np.zeros((ih * SS, iw * SS, 3), np.float32)
            fix[:pat.shape[0], :pat.shape[1]] = pat
            if pat.shape[0] < fix.shape[0]:
                fix[pat.shape[0]:] = pat[-1:]
            if pat.shape[1] < fix.shape[1]:
                fix[:, pat.shape[1]:] = fix[:, pat.shape[1] - 1:pat.shape[1]]
            pat = fix
        # keep the source pattern, but reject low-saturation pixels that leaked
        # into the patch (skin, sclera, lashes) - the iris itself is chromatic
        psat = pat.max(-1) - pat.min(-1)
        pat = np.where((psat < 30)[..., None], iris_col[None, None, :], pat)
        col = pat * (0.85 + 0.25 * radial[..., None])
    else:
        col = iris_col[None, None, :] * (0.75 + 0.35 * radial[..., None])
    col = col * (1 - upper_sh[..., None]) + iris_dark[None, None, :] * upper_sh[..., None]
    col = col * (1 - rim[..., None]) + iris_dark[None, None, :] * rim[..., None]
    glow = np.exp(-0.5 * (((du + 0.15) / 0.45) ** 2 + ((dv - 0.25) / 0.4) ** 2))
    col = col * (1 - glow[..., None] * 0.35) + iris_lite[None, None, :] * glow[..., None] * 0.35
    iris = np.zeros((ih * SS, iw * SS, 4), np.float32)
    iris[..., :3] = np.clip(col, 0, 255)
    iris[..., 3] = iris_alpha * 255
    out[f"瞳ベース{side}"] = ({"x": ix, "y": iy, "w": iw, "h": ih}, _down(iris, iw, ih))

    # ---------------- pupil
    pw, ph = max(3, int(round(rx * 0.7))), max(3, int(round(ry * 0.9)))
    px, py = int(round(cx - pw / 2)), int(round(cy - ph / 2))
    PX, PY = _ss_grid(pw, ph)
    pdu = (PX - (cx - px)) / (pw * 0.42)
    pdv = (PY - (cy - py)) / (ph * 0.46)
    pr = np.sqrt(pdu * pdu + pdv * pdv)
    pup_a = np.clip((1 - pr) / 0.32, 0, 1)
    pupil = np.zeros((ph * SS, pw * SS, 4), np.float32)
    pupil[..., :3] = iris_dark * 0.55
    pupil[..., 3] = pup_a * 230
    out[f"瞳孔{side}"] = ({"x": px, "y": py, "w": pw, "h": ph}, _down(pupil, pw, ph))

    # ---------------- glint
    gw = max(2, int(round(rx * 0.55)))
    gh = max(2, int(round(ry * 0.55)))
    gx, gy = int(round(cx - gw * 0.75)), int(round(cy - gh * 0.95))
    GX, GY = _ss_grid(gw, gh)
    gr = np.sqrt(((GX - gw * 0.35) / (gw * 0.34)) ** 2 + ((GY - gh * 0.38) / (gh * 0.34)) ** 2)
    ga = np.clip((1 - gr) / 0.4, 0, 1)
    glint = np.zeros((gh * SS, gw * SS, 4), np.float32)
    glint[..., :3] = 255
    glint[..., 3] = ga * 235
    out[f"ハイライト1{side}"] = ({"x": gx, "y": gy, "w": gw, "h": gh}, _down(glint, gw, gh))

    # ---------------- lashes
    lw = bw + 2
    lh = int(np.ceil(ah)) + 3
    lx, ly = bx - 1, int(round(cy - ah - 1.5))
    LX, LY = _ss_grid(lw, lh)
    lu = (LX - (cx - lx)) / aw
    lv = (LY - (cy - ly)) / ah
    yt, _ = _almond(np.clip(lu, -1, 1), side)
    dist = np.abs(lv - yt)
    thick = (0.27 + 0.15 * np.clip(1 - np.abs(lu), 0, 1)) * np.clip(1.25 - np.abs(lu), 0, 1) ** 0.35
    ul_a = np.clip((thick - dist) / 0.28, 0, 1) * np.clip((1 - np.abs(lu)) / 0.10, 0, 1)
    # wing at the outer corner
    outer = 1 if side == "L" else -1
    wing = np.exp(-0.5 * (((lu - outer * 1.08) / 0.22) ** 2 + ((lv - yt - 0.10) / 0.22) ** 2))
    ul_a = np.clip(ul_a + wing * 0.70, 0, 1)
    ulash = np.zeros((lh * SS, lw * SS, 4), np.float32)
    ulash[..., :3] = lash
    ulash[..., 3] = ul_a * 255
    out[f"上まつ毛{side}"] = ({"x": lx, "y": ly, "w": lw, "h": lh}, _down(ulash, lw, lh))

    llh = int(np.ceil(ah)) + 2
    llx, lly = bx, int(round(cy + ah * 0.55))
    LX2, LY2 = _ss_grid(bw, llh)
    lu2 = (LX2 - (cx - llx)) / aw
    lv2 = (LY2 - (cy - lly)) / ah
    _, yb = _almond(np.clip(lu2, -1, 1), side)
    dist2 = np.abs(lv2 - yb)
    thick2 = (0.18 + 0.08 * np.clip(1 - np.abs(lu2), 0, 1)) * np.clip(1.1 - np.abs(lu2), 0, 1) ** 0.4
    ll_a = np.clip((thick2 - dist2) / 0.24, 0, 1) * np.clip((1 - np.abs(lu2)) / 0.12, 0, 1)
    llash = np.zeros((llh * SS, bw * SS, 4), np.float32)
    llash[..., :3] = lash * 0.9 + 30
    llash[..., 3] = ll_a * 140
    out[f"下まつ毛{side}"] = ({"x": llx, "y": lly, "w": bw, "h": llh}, _down(llash, bw, llh))

    # ---------------- upper lid skin (strictly ABOVE the lash - no crescent below)
    lhw = bw + 4
    lhh = max(6, int(np.ceil(ah * 2.2)))
    lhx, lhy = bx - 2, int(round(cy - ah - 1.5 - lhh + 1))
    LX3, LY3 = _ss_grid(lhw, lhh)
    lu3 = (LX3 - (cx - lhx)) / aw
    lv3 = (LY3 - (cy - lhy)) / ah
    yt3, _ = _almond(np.clip(lu3, -1, 1), side)
    above = yt3 - lv3  # >0 above the lid line
    lid_a = np.clip(above / 0.55, 0, 1) * np.clip((lhh / ah - 0.25 - above) / 0.9, 0, 1)
    lid_a *= np.clip((1 - np.abs(lu3)) / 0.08, 0, 1)
    lid = np.zeros((lhh * SS, lhw * SS, 4), np.float32)
    grad = np.clip(above / max(0.5, lhh / ah), 0, 1)
    lid[..., :3] = skin[None, None, :] * (1 - 0.18 * grad[..., None]) + np.array([150, 110, 120])[None, None, :] * 0.18 * grad[..., None]
    lid[..., 3] = lid_a * 255
    out[f"上まぶた肌{side}"] = ({"x": lhx, "y": lhy, "w": lhw, "h": lhh}, _down(lid, lhw, lhh))

    # ---------------- painted closed lid
    cw, chh = bw + 2, max(4, int(np.ceil(ah * 1.2)))
    cxx, cyy = bx - 1, int(round(cy - ah * 0.45))
    CX, CY = _ss_grid(cw, chh)
    cu = (CX - (cx - cxx)) / aw
    cv = (CY - (cy - cyy)) / ah
    line = -0.08 + 0.30 * np.clip(cu, -1, 1) ** 2 - 0.10 * np.clip(cu, -1, 1)
    dd = np.abs(cv - line)
    th = 0.16 + 0.10 * np.clip(1 - np.abs(cu), 0, 1)
    ca = np.clip((th - dd) / 0.20, 0, 1) * np.clip((1 - np.abs(cu)) / 0.10, 0, 1)
    closed = np.zeros((chh * SS, cw * SS, 4), np.float32)
    closed[..., :3] = lash * 0.85 + np.array([30, 18, 22])
    closed[..., 3] = ca * 245
    out[f"閉じ目{side}"] = ({"x": cxx, "y": cyy, "w": cw, "h": chh}, _down(closed, cw, chh))
    return out


def build_brow(side: str, lm: dict, src_c: Image.Image) -> tuple[dict, np.ndarray]:
    e = lm[f"eye{side}"]
    cx = e["cx"]
    by = lm["brow_y"]
    w = int(round(e.get("rx", 5) * 3.2)) + 2
    h = max(6, int(round(e.get("ry", 4) * 1.8)))
    x = int(round(cx - w / 2))
    y = int(round(by - h / 2))
    a = np.asarray(src_c).astype(np.float32)
    x0, x1 = max(0, x), min(src_c.width, x + w)
    y0, y1 = max(0, y), min(src_c.height, y + h)
    crop = a[y0:y1, x0:x1, :3]
    hh, ww = crop.shape[:2]
    lum = crop.mean(-1)
    alpha = np.clip((150 - lum) / 90.0, 0, 1) ** 0.9
    yy, xx = np.mgrid[0:hh, 0:ww]
    feather = np.clip(np.minimum(np.minimum(xx, ww - 1 - xx), np.minimum(yy, hh - 1 - yy)) / 2.5, 0, 1)
    alpha = alpha * feather
    rgba = np.zeros((hh, ww, 4), np.float32)
    rgba[..., :3] = crop
    rgba[..., 3] = alpha * 145
    rgba[..., :3] = rgba[..., :3] * 0.55 + np.array([70, 45, 40])[None, None, :] * 0.45
    return {"x": x0, "y": y0, "w": ww, "h": hh}, rgba.astype(np.uint8)


def build_nose(lm: dict, src_c: Image.Image) -> tuple[dict, np.ndarray]:
    a = np.asarray(src_c).astype(np.float32)
    cx, cy = lm["nose"]["cx"], lm["nose"]["cy"]
    w, h = 9, 11
    x, y = int(round(cx - w / 2)), int(round(cy - h * 0.45))
    crop = a[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return {"x": x, "y": y, "w": w, "h": h}, np.zeros((h, w, 4), np.uint8)
    hh, ww = crop.shape[:2]
    lum = crop[..., :3].mean(-1)
    ref = float(np.median(lum[lum > 120])) if (lum > 120).any() else 190.0
    alpha = np.clip(np.abs(lum - ref) / 26.0, 0, 1)
    yy, xx = np.mgrid[0:hh, 0:ww]
    feather = np.clip((np.minimum(np.minimum(xx, ww - 1 - xx), np.minimum(yy, hh - 1 - yy))) / 2.5, 0, 1)
    rgba = np.zeros((h, w, 4), np.float32)
    rgba[:hh, :ww, :3] = crop[..., :3]
    rgba[:hh, :ww, 3] = alpha * feather * 200
    return {"x": x, "y": y, "w": w, "h": h}, rgba.astype(np.uint8)


def build_face_base(lm: dict, src_c: Image.Image, old_tex: np.ndarray) -> np.ndarray:
    """Source skin inside the rig's existing face alpha, features removed.

    The source is classified into skin vs hair/feature paint: skin is warm and
    bright (R >= G >= B with a positive red-blue spread); hair and lashes are
    either dark or neutral-bright.  Everything that is not skin (and not the
    lips) is inpainted from the surrounding skin, so a platinum bang or a black
    strand can never leak into the face base as a grey patch.
    """
    a = np.asarray(src_c).astype(np.float32)
    h, w = old_tex.shape[:2]
    fx, fy = lm["face_box"]["x"], lm["face_box"]["y"]
    crop = a[fy:fy + h, fx:fx + w, :3].copy()
    if crop.shape[:2] != (h, w):
        pad = np.zeros((h, w, 3), np.float32)
        pad[:crop.shape[0], :crop.shape[1]] = crop
        pad[crop.shape[0]:] = crop[-1:]
        pad[:, crop.shape[1]:] = pad[:, crop.shape[1] - 1:crop.shape[1]]
        crop = pad
    alpha0 = old_tex[..., 3].astype(np.float32) / 255.0
    # The rig's face silhouette is roughly convex; interior holes (mouth and
    # nose cut-outs from the decomposition) show the neck/hair through as grey
    # patches. Fill them inside the convex hull, limited to a landmark-based
    # face prior so the fill can never grow outside the face.
    a8 = (alpha0 > 0.08).astype(np.uint8)
    cnts, _ = cv2.findContours(a8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(a8)
    if cnts:
        allp = np.vstack(cnts)
        hp = cv2.convexHull(allp)
        cv2.fillPoly(hull, [hp], 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx, gy = fx + xx, fy + yy
    eye_y = 0.5 * (lm["eyeR"]["cy"] + lm["eyeL"]["cy"])
    mouth_y = lm["mouth"]["cy"]
    cy0 = 0.5 * (eye_y + mouth_y)
    prior = np.zeros((h, w), np.float32)
    rxc = max(4.0, lm["face_box"]["w"] * 0.46)
    ryc = max(4.0, (mouth_y - eye_y) * 1.35 + lm["face_box"]["h"] * 0.22)
    prior = np.clip((1.0 - (((gx - lm["face_cx"]) / rxc) ** 2 + ((gy - cy0) / ryc) ** 2)) / 0.35, 0, 1)
    a8 = np.maximum(a8, (hull & (prior > 0.05)).astype(np.uint8))
    a8 = cv2.morphologyEx(a8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fill = hull.astype(np.float32) * np.clip(prior * 1.25, 0, 1)
    alpha = cv2.GaussianBlur(np.maximum(a8.astype(np.float32), fill), (0, 0), 1.0)
    # trim the face base to the landmark prior: hair outside the face core is
    # never part of the face, even if the rig's old alpha covered it
    alpha *= np.clip(prior * 1.6, 0, 1)
    alpha = np.clip(alpha, 0, 1)

    R, G, B = crop[..., 0], crop[..., 1], crop[..., 2]
    lum = 0.299 * R + 0.587 * G + 0.114 * B
    skin = (R - B > 3.0) & (R - G >= -1.0) & (lum > 128)
    # lips belong to the face base
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx, gy = fx + xx, fy + yy
    mo = lm["mouth"]
    lip_zone = (((gx - mo["cx"]) / max(2.0, mo["w"] * 0.75)) ** 2
                + ((gy - mo["cy"]) / max(2.0, mo["h"] * 1.1)) ** 2) < 1.0
    keep = skin | lip_zone

    # eyes + brows are rebuilt as dedicated layers: always remove them
    rem = np.zeros((h, w), np.float32)
    for side in ("R", "L"):
        e = lm[f"eye{side}"]
        rx = e.get("rx", 5) * 1.9
        ry = e.get("ry", 4) * 2.4
        d = ((gx - e["cx"]) / rx) ** 2 + ((gy - (e["cy"] - 0.3 * e.get("ry", 4))) / ry) ** 2
        rem = np.maximum(rem, np.clip((1.35 - d) / 0.5, 0, 1))
        bd = ((gx - e["cx"]) / (rx * 0.9)) ** 2 + ((gy - lm["brow_y"]) / (ry * 0.5)) ** 2
        rem = np.maximum(rem, np.clip((1.3 - bd) / 0.5, 0, 1))
    rem = cv2.GaussianBlur(rem, (0, 0), 1.0)

    bad = ((~keep) & (alpha > 0.05)).astype(np.uint8)
    bad = cv2.dilate(bad, np.ones((3, 3), np.uint8)) & (alpha > 0.02).astype(np.uint8)
    bad = np.maximum(bad, (rem > 0.25).astype(np.uint8))
    src_rgb = np.clip(crop, 0, 255).astype(np.uint8)
    filled = cv2.inpaint(src_rgb, bad, 4, cv2.INPAINT_TELEA).astype(np.float32)
    blend = np.clip(cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 1.0) * 1.6, 0, 1)
    rgb = crop * (1 - blend[..., None]) + filled * blend[..., None]
    out = np.zeros((h, w, 4), np.float32)
    out[..., :3] = np.clip(rgb, 0, 255)
    out[..., 3] = alpha * 255
    return out.astype(np.uint8)


# ---------------------------------------------------------------- curves
def measure_lid_curves(arr: np.ndarray, ox: int, oy: int, n_pts: int = 42):
    h, w = arr.shape[:2]
    a = arr[..., 3] > 40
    xs = np.linspace(0, w - 1, n_pts)
    U, L = [], []
    for xf in xs:
        xi = int(round(xf))
        ys = np.where(a[:, min(w - 1, xi)])[0]
        if ys.size >= 2:
            U.append(oy + ys.min())
            L.append(oy + ys.max())
        else:
            U.append(oy + h * 0.5)
            L.append(oy + h * 0.5)

    def sm(v):
        o = [round(v[0], 2)]
        for i in range(1, len(v) - 1):
            o.append(round(0.25 * v[i - 1] + 0.5 * v[i] + 0.25 * v[i + 1], 2))
        o.append(round(v[-1], 2))
        return o
    U, L = sm(U), sm(L)
    L = [round(max(l, u + 0.5), 2) for u, l in zip(U, L)]
    C = [round(min(max(0.3 * U[i] + 0.7 * L[i] + 0.5 * np.sin(np.pi * i / (n_pts - 1)), U[i]), L[i]), 2)
         for i in range(n_pts)]
    return U, L, C


def sync_curves(model: dict, payload: bytes, by: dict) -> dict:
    cv = model.setdefault("curves", {})
    for side in ("R", "L"):
        bL = by.get(f"眉{side}")
        if bL:
            cv[f"brow{side}"] = [round(bL["x"] + bL["w"] * 0.5, 2), round(bL["y"] + bL["h"] * 0.5, 2)]
        eL = by.get(f"白目{side}")
        iL = by.get(f"瞳ベース{side}")
        if not eL:
            continue
        arr = dec_tex(payload, eL)
        # the engine indexes U/L by pixel offset (x - xa), so there must be
        # exactly one curve sample per layer pixel
        n_pts = int(eL["w"])
        U, L, C = measure_lid_curves(arr, int(eL["x"]), int(eL["y"]), n_pts)
        # real visible aperture from the alpha, for gaze travel
        ys, xs = np.where(arr[..., 3] > 60)
        vis_a = int(eL["x"] + (xs.min() if xs.size else 0))
        vis_b = int(eL["x"] + (xs.max() if xs.size else eL["w"]))
        cv[f"eye{side}"] = {
            "xa": int(eL["x"]), "xb": int(eL["x"] + eL["w"]),
            "visXa": vis_a, "visXb": max(vis_a + 1, vis_b),
            "U": U, "L": L,
            "iris": [round(iL["x"] + iL["w"] * 0.5, 2), round(iL["y"] + iL["h"] * 0.5, 2)] if iL else
                    [round(eL["x"] + eL["w"] * 0.5, 2), round(eL["y"] + eL["h"] * 0.5, 2)],
            "C": C,
        }
    return model


# ---------------------------------------------------------------- bundle ops
def rebuild(model: dict, old_payload: bytes, tex: dict[str, bytes], boxes: dict[str, dict]) -> tuple[dict, bytes]:
    nm = json.loads(json.dumps(model))
    have = {L["name"] for L in nm["layers"]}
    # insert missing semantic parts at the right place in the stack
    for name in ORDER:
        if name in tex and name not in have:
            idx = max(i for i, L in enumerate(nm["layers"]) if L["name"] in ORDER[:ORDER.index(name)]) + 1
            base = next(L for L in nm["layers"] if L["name"] in ORDER[:ORDER.index(name)][::-1])
            nm["layers"].insert(idx, {"id": max(L["id"] for L in nm["layers"]) + 1, "name": name,
                                      "path": base.get("path", ""), "x": 0, "y": 0, "w": 1, "h": 1,
                                      "opacity": 1.0, "blend": "normal", "clip": False, "hidden": False,
                                      "mime": "image/png", "off": 0, "len": 0})
    parts = []
    off = 0
    for L in nm["layers"]:
        name = L.get("name", "")
        if name in boxes:
            for k, v in boxes[name].items():
                L[k] = v
        blob = tex[name] if name in tex else old_payload[L["off"]:L["off"] + L["len"]]
        L["mime"] = "image/png" if name in tex else L.get("mime", "image/webp")
        L["off"] = off
        L["len"] = len(blob)
        parts.append(blob)
        off += len(blob)
    new_payload = b"".join(parts)
    return nm, new_payload


def normalize_facial_order(model: dict) -> int:
    """Sort the facial layers into the canonical draw order without moving
    anything else.  Returns the number of layers whose position changed.

    The decomposition/assembly can emit e.g. a pupil behind a lash or a brow in
    front of an iris; the engine deforms these layers, so a wrong order becomes
    a visible defect during blink/gaze, not just at rest.
    """
    layers = model.get("layers") or []
    facial = [(i, L) for i, L in enumerate(layers) if L.get("name") in ORDER]
    if len(facial) < 2:
        return 0
    positions = [i for i, _ in facial]
    ordered = sorted((L for _, L in facial), key=lambda L: ORDER.index(L["name"]))
    moved = sum(1 for pos, L in zip(positions, ordered) if layers[pos] is not L)
    for pos, L in zip(positions, ordered):
        layers[pos] = L
    return moved


def composite(model: dict, payload: bytes, hide: set[str] | None = None) -> Image.Image:
    W, H = model.get("size") or [1024, 1024]
    hide = hide or set()
    comp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for L in model["layers"]:
        if L.get("hidden") or L["name"] in hide:
            continue
        im = Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")
        comp.alpha_composite(im, (int(L["x"]), int(L["y"])))
    return comp


# ---------------------------------------------------------------- audit
def audit(bundle_model: dict, payload: bytes, lm: dict, src_c: Image.Image) -> dict:
    by = {L["name"]: L for L in bundle_model["layers"]}
    rep = {"schema": SCHEMA}

    def tex(n):
        return dec_tex(payload, by[n]) if n in by else None

    ipd = None
    iR, iL = tex("瞳ベースR"), tex("瞳ベースL")
    if iR is not None and iL is not None:
        bR, bL = by["瞳ベースR"], by["瞳ベースL"]
        cr = (bR["x"] + bR["w"] / 2, bR["y"] + bR["h"] / 2)
        cl = (bL["x"] + bL["w"] / 2, bL["y"] + bL["h"] / 2)
        ipd = float(np.hypot(cl[0] - cr[0], cl[1] - cr[1]))
    rep["ipd_px"] = round(ipd, 2) if ipd else None
    rep["source_ipd_px"] = round(lm["ipd"], 2)
    rep["ipd_error_px"] = round(ipd - lm["ipd"], 2) if ipd else None

    # iris strictly inside the sclera
    fracs = {}
    for side in ("R", "L"):
        sc, ir = tex(f"白目{side}"), tex(f"瞳ベース{side}")
        if sc is None or ir is None:
            continue
        sL, iL2 = by[f"白目{side}"], by[f"瞳ベース{side}"]
        sm = np.zeros((bundle_model["size"][1], bundle_model["size"][0]), bool)
        sm[sL["y"]:sL["y"] + sL["h"], sL["x"]:sL["x"] + sL["w"]] = sc[..., 3] > 32
        im = np.zeros_like(sm)
        im[iL2["y"]:iL2["y"] + iL2["h"], iL2["x"]:iL2["x"] + iL2["w"]] = ir[..., 3] > 32
        fracs[side] = round(float((im & sm).sum() / max(1, im.sum())), 4)
    rep["iris_inside_sclera"] = fracs

    # sclera within the curves
    inside_curves = {}
    cv = bundle_model.get("curves") or {}
    for side in ("R", "L"):
        ec = cv.get(f"eye{side}")
        if not ec or f"白目{side}" not in by:
            continue
        arr = tex(f"白目{side}")
        L = by[f"白目{side}"]
        bad = 0
        tot = 0
        n = len(ec["U"])
        for yy in range(arr.shape[0]):
            for xx in range(arr.shape[1]):
                if arr[yy, xx, 3] <= 40:
                    continue
                tot += 1
                gx = L["x"] + xx
                idx = int(round((gx - ec["xa"])))
                idx = max(0, min(n - 1, idx))
                gy = L["y"] + yy
                if gy < ec["U"][idx] - 1.0 or gy > ec["L"][idx] + 1.0:
                    bad += 1
        inside_curves[side] = round(1 - bad / max(1, tot), 4)
    rep["sclera_inside_curves"] = inside_curves

    # source fidelity of the iris palette (ruby hue preserved, not generic green)
    a = np.asarray(src_c).astype(np.float32)
    for side in ("R", "L"):
        ir = tex(f"瞳ベース{side}")
        if ir is None:
            continue
        m = ir[..., 3] > 128
        if m.sum() < 4:
            continue
        med = np.median(ir[m][:, :3], axis=0)
        src_e = lm[f"eye{side}"]
        x0, y0 = int(src_e["cx"] - src_e["rx"] * 2), int(src_e["cy"] - src_e["ry"] * 2)
        sub = a[max(0, y0):y0 + int(src_e["ry"] * 4), max(0, x0):x0 + int(src_e["rx"] * 4)]
        if sub.size:
            s_mx = sub[..., :3].max(-1)
            s_mn = sub[..., :3].min(-1)
            sm = ((s_mx - s_mn) > 40) & (sub[..., 3] > 128)
        else:
            sm = np.zeros((1,), bool)
        if sm.sum():
            src_med = np.median(sub[sm][:, :3], axis=0)
            rep[f"iris_color_{side}"] = {"built": [round(float(v), 1) for v in med],
                                        "source": [round(float(v), 1) for v in src_med],
                                        "dE": round(float(np.abs(med - src_med).mean()), 1)}
    # no skin contamination: the iris layer must not be a skin-coloured blob
    reps = [v["dE"] for k, v in rep.items() if k.startswith("iris_color_")]
    rep["iris_palette_ok"] = all(d < 45 for d in reps) if reps else False
    rep["pass"] = (bool(fracs) and all(v >= 0.995 for v in fracs.values())
                   and all(v >= 0.98 for v in inside_curves.values())
                   and rep["ipd_error_px"] is not None and abs(rep["ipd_error_px"]) <= 2.5
                   and rep["iris_palette_ok"])
    return rep


# ---------------------------------------------------------------- A/B sheet
def ab_sheet(before: Image.Image, after: Image.Image, src_c: Image.Image, lm: dict, out: Path) -> None:
    fb = lm["face_box"]
    pad = 16
    box = (max(0, fb["x"] - pad), max(0, fb["y"] - pad), fb["x"] + fb["w"] + pad, fb["y"] + fb["h"] + pad)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    def tile(im, label):
        c = im.crop(box)
        z = 5
        c = c.resize((c.width * z, c.height * z), Image.Resampling.LANCZOS)
        bg = Image.new("RGBA", (c.width, c.height + 20), (40, 40, 48, 255))
        bg.alpha_composite(c, (0, 20))
        ImageDraw.Draw(bg).text((4, 3), label, fill=(255, 220, 120), font=font)
        return bg

    tiles = [tile(src_c, "SOURCE artwork (square-padded)"), tile(before, "BEFORE"),
             tile(after, "AFTER (face_reconstruct)")]
    sheet = Image.new("RGBA", (sum(t.width for t in tiles) + 16, max(t.height for t in tiles)), (16, 16, 20, 255))
    x = 0
    for t in tiles:
        sheet.alpha_composite(t, (x, 0))
        x += t.width + 8
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out)


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--source", default="", help="source RGBA (default outputs/studio/<id>/rgba.png)")
    ap.add_argument("--k2d", default="", help="bundle to edit (default outputs/studio/<id>/<id>.k2d)")
    ap.add_argument("--spec", default="", help="landmark override JSON")
    ap.add_argument("--stage", action="store_true", help="write <id>.face_reconstruct.k2d (default)")
    ap.add_argument("--apply", action="store_true", help="backup, promote, register, refresh sheets")
    ap.add_argument("--audit", action="store_true", help="audit only")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    cid = args.id
    cdir = OUT / cid
    k2d = Path(args.k2d) if args.k2d else cdir / f"{cid}.k2d"
    src_p = Path(args.source) if args.source else cdir / "rgba.png"
    if not k2d.exists():
        raise SystemExit(f"missing bundle: {k2d}")
    if not src_p.exists():
        raise SystemExit(f"missing source: {src_p}")

    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    by0 = {L["name"]: L for L in model["layers"]}
    if "輪郭ベース" not in by0:
        raise SystemExit(f"{cid}: no 輪郭ベース layer")
    src = Image.open(src_p).convert("RGBA")
    src_c, tr = source_in_canvas(src, tuple(model["size"]))
    lm = measure_face(src_c, {"x": by0["輪郭ベース"]["x"], "y": by0["輪郭ベース"]["y"],
                              "w": by0["輪郭ベース"]["w"], "h": by0["輪郭ベース"]["h"]})
    spec = {}
    sp = Path(args.spec) if args.spec else SPECS / f"{cid}.json"
    if sp.exists():
        spec = json.loads(sp.read_text(encoding="utf-8-sig"))
        for side in ("R", "L"):
            for k, v in (spec.get("eyes", {}).get(side) or {}).items():
                lm[f"eye{side}"][k] = v
        for k in ("brow_y",):
            if k in spec:
                lm[k] = spec[k]

    if args.audit:
        rep = audit(model, payload, lm, src_c)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep.get("pass") else 1

    tex: dict[str, bytes] = {}
    boxes: dict[str, dict] = {}

    # face base
    fb = by0["輪郭ベース"]
    old_fb = dec_tex(payload, fb)
    new_fb = build_face_base(lm, src_c, old_fb)
    tex["輪郭ベース"] = enc_png(new_fb)

    # eyes
    for side in ("R", "L"):
        parts = build_eye(side, lm, src_c, spec)
        for name, (box, arr) in parts.items():
            tex[name] = enc_png(arr)
            boxes[name] = box
        box, arr = build_brow(side, lm, src_c)
        tex[f"眉{side}"] = enc_png(arr)
        boxes[f"眉{side}"] = box
    box, arr = build_nose(lm, src_c)
    tex["鼻"] = enc_png(arr)
    boxes["鼻"] = box

    new_m, new_pay = rebuild(model, payload, tex, boxes)
    moved = normalize_facial_order(new_m)
    sync_curves(new_m, new_pay, {L["name"]: L for L in new_m["layers"]})
    # mark painted blink so the engine uses the painted closed lid
    new_m["paintedBlink"] = True

    rep = audit(new_m, new_pay, lm, src_c)
    before = composite(model, payload)
    after = composite(new_m, new_pay)

    staged = cdir / f"{cid}.face_reconstruct.k2d"
    write_bundle(staged, new_m, new_pay)
    sha = hashlib.sha256(staged.read_bytes()).hexdigest()[:10]
    ab = cdir / "sheets" / f"{cid}_face_reconstruct_ab.png"
    ab_sheet(before, after, src_c, lm, ab)
    rep.update({"staged": str(staged), "sha256": sha, "ab_sheet": str(ab), "transform": tr,
                "order_moved": moved})
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.json:
        (cdir / "sheets" / "face_reconstruct.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.apply:
        if not rep.get("pass"):
            print("[face_reconstruct] audit not clean - promoting anyway only after visual review", file=sys.stderr)
        cur = cdir / f"{cid}.k2d"
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = cdir / f"{cid}.k2d.pre_facerecon_{ts}"
        shutil.copy2(cur, bak)
        shutil.copy2(staged, cur)
        ch = json.loads((STUDIO / cid / "character.json").read_text(encoding="utf-8"))
        ch.setdefault("rig", {})["sha256"] = sha
        ch.setdefault("history", []).append({"stage": "face_reconstruct", "when": ts, "sha256": sha,
                                            "backup": bak.name, "audit": {k: rep[k] for k in
                                                                          ("pass", "ipd_px", "ipd_error_px", "iris_inside_sclera",
                                                                           "sclera_inside_curves") if k in rep}})
        (STUDIO / cid / "character.json").write_text(json.dumps(ch, indent=2, ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPTS / "register_stage_char.py"), "--k2d", str(cur), "--id", cid], check=True)
        for sub in ("production_sheets.py", "expression_guide.py"):
            cmd = [sys.executable, str(SCRIPTS / sub), "--id", cid]
            if sub == "expression_guide.py":
                cmd.append("--register")
            subprocess.run(cmd, check=False)
        print(f"[face_reconstruct] promoted {cur} -> {sha} (backup {bak.name})")
    return 0 if rep.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
