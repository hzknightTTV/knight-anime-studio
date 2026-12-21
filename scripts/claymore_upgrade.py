"""Upgrade Claymore hair (using V5 pure-back-hair + clean strand techniques)
and facial animation parts (using Celeste demo oc_celeste as quality reference).

Non-destructive: writes a staged bundle (`claymore.upgraded.k2d`) and visual
A/B comparison sheets.  With `--apply`, creates a timestamped `pre_upgrade_*`
backup, promotes the bundle, updates `studio/claymore/character.json`, and
syncs the live stage via `studio.py register claymore`.

Usage:
  python scripts/claymore_upgrade.py --stage
  python scripts/claymore_upgrade.py --apply
"""
from __future__ import annotations

import argparse
import base64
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
from PIL import Image, ImageDraw, ImageFilter

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle, write_bundle  # noqa: E402
from mouth_interior import uv_rest_map  # noqa: E402

OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
CID = "claymore"


def _enc_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _dec_tex(payload: bytes, L: dict) -> np.ndarray:
    return np.asarray(
        Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
    ).copy()


def _dec_f32(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype="<f4")


def _dec_u16(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype="<u2")


# ------------------------------------------------------------------ HAIR (V5)
def _decontaminate_silver_edge(rgba: np.ndarray, edge_px: int = 3) -> np.ndarray:
    """Remove dark translucent rim halo along the outer hair silhouette by pulling
    edge RGB toward nearest bright interior silver hair pixels."""
    out = rgba.copy().astype(np.float32)
    a = out[..., 3]
    solid = a > 190
    if solid.sum() < 100:
        return rgba
    rim = (a > 12) & (~cv2.erode(solid.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=edge_px).astype(bool))
    # Dilate solid RGB outward to replace dark fringe colors
    rgb = out[..., :3].copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    # Simple weighted blur from solid pixels only
    w_s = solid.astype(np.float32)
    num = cv2.GaussianBlur(rgb * w_s[..., None], (0, 0), 3.0)
    den = cv2.GaussianBlur(w_s, (0, 0), 3.0)[..., None]
    fill = np.where(den > 1e-4, num / np.maximum(1e-4, den), rgb)
    lum_orig = rgb.mean(axis=2)
    lum_fill = fill.mean(axis=2)
    # Only lift darker edge pixels toward the clean interior silver (never darken highlights)
    lift = rim & (lum_fill > lum_orig + 8.0)
    out[..., :3][lift] = (rgb[lift] * 0.25 + fill[lift] * 0.75)
    # Slightly tighten very faint outer alpha halo (< 48)
    out[..., 3] = np.where(out[..., 3] < 48, out[..., 3] * 0.35, out[..., 3])
    return np.clip(out, 0, 255).astype(np.uint8)


def _sharpen_silver_hair(rgba: np.ndarray, amount: float = 0.35, radius: float = 1.2) -> np.ndarray:
    """Gentle edge-aware unsharp mask that keeps pearlescent silver highlights intact."""
    out = rgba.copy().astype(np.float32)
    rgb = out[..., :3]
    blur = cv2.GaussianBlur(rgb, (0, 0), radius)
    sharp = rgb + amount * (rgb - blur)
    out[..., :3] = np.clip(sharp, 0, 255)
    return out.astype(np.uint8)


def _harmonize_hair_tone(rgba: np.ndarray, target_rgb: tuple[float, float, float] = (206, 204, 210),
                         strength: float = 0.16) -> np.ndarray:
    """Subtle Lab luminance/tint harmonization across hair layers without crushing highlights."""
    a = rgba[..., 3] > 20
    if a.sum() < 100:
        return rgba
    out = rgba.copy()
    lab = cv2.cvtColor(out[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    t_lab = cv2.cvtColor(np.array([[target_rgb]], np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    for c in (1, 2):
        med = float(np.median(lab[..., c][a]))
        lab[..., c] = np.clip(lab[..., c] + (t_lab[c] - med) * strength, 0, 255)
    out[..., :3] = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out


def build_pure_hair_layers(model: dict, payload: bytes, char_dir: Path) -> dict[str, np.ndarray]:
    """Replace face/armor-contaminated back hair with pure `head/claymore/back hair.png`
    (matching V5/V6's pure faceless back-hair architecture) and clean `前髪`."""
    bh_path = char_dir / "head" / CID / "back hair.png"
    fh_path = char_dir / "head" / CID / "front hair.png"
    bh_1k = Image.open(bh_path).convert("RGBA")
    fh_1k = Image.open(fh_path).convert("RGBA")

    # Exact 2x registration from 1024x1024 source to 2048x2048 K2D canvas
    bh_2k = np.asarray(bh_1k.resize((2048, 2048), Image.LANCZOS)).copy()
    fh_2k = np.asarray(fh_1k.resize((2048, 2048), Image.LANCZOS)).copy()
    # Gentle sharpening to bring out crisp silver strand flow like V5
    bh_2k = _sharpen_silver_hair(bh_2k, amount=0.45, radius=1.1)
    fh_2k = _sharpen_silver_hair(fh_2k, amount=0.38, radius=1.0)

    # Zero very faint background haze from decomposition
    bh_2k[..., 3] = np.where(bh_2k[..., 3] < 24, 0, bh_2k[..., 3])
    fh_2k[..., 3] = np.where(fh_2k[..., 3] < 24, 0, fh_2k[..., 3])

    by_name = {L["name"]: L for L in model["layers"]}
    updates: dict[str, np.ndarray] = {}

    # 1. 後頭部: 100% pure faceless flowing silver hair (zero face/eyes/lips/neck!)
    L0 = by_name["後頭部"]
    x0, y0, w0, h0 = L0["x"], L0["y"], L0["w"], L0["h"]
    crop0 = bh_2k[y0 : y0 + h0, x0 : x0 + w0].copy()
    # Softly fade bottom edge so it blends smoothly behind the neck/collar
    yy = np.linspace(0, 1, h0, dtype=np.float32)[:, None]
    bot_fade = np.clip((1.0 - yy) / 0.14, 0, 1)
    crop0[..., 3] = (crop0[..., 3].astype(np.float32) * bot_fade).astype(np.uint8)
    # Soften extreme outer top edge slightly to remove any crisp halo behind front hair
    crop0 = _decontaminate_silver_edge(crop0, edge_px=2)
    crop0 = _harmonize_hair_tone(crop0, strength=0.20)
    updates["後頭部"] = crop0

    # 2. 後髪右束 & 後髪左束: keep crisp lower curls, replace blurry/face-contaminated
    #    upper & inner region with pure flowing silver strands from head/back hair.png
    for name in ("後髪右束", "後髪左束"):
        L = by_name[name]
        x, y, w, h = L["x"], L["y"], L["w"], L["h"]
        orig = _dec_tex(payload, L)
        pure = bh_2k[y : y + h, x : x + w].copy()

        # Vertical blend: 100% pure in head/upper-shoulder region, smooth transition to orig curls below
        ys = np.arange(h, dtype=np.float32) + y
        # In 2048 canvas space, pure back hair ends around y=896; transition nicely over y=620..820
        t_pure = np.clip((820.0 - ys) / (820.0 - 620.0), 0.0, 1.0)[:, None]
        pa = (pure[..., 3].astype(np.float32) / 255.0)
        oa = (orig[..., 3].astype(np.float32) / 255.0)

        # Remove hard vertical inner seam contamination in orig above y=560 where pure exists
        # Use pure directly wherever t_pure is high and pure has coverage
        # Below y=620 blend pure over orig proportionally
        out = np.zeros_like(orig, dtype=np.float32)
        w_pure = t_pure * np.clip(pa * 1.4, 0.0, 1.0)
        # Keep pure RGB & alpha in upper region, smooth mix in overlap
        rgb_mix = orig[..., :3].astype(np.float32) * (1.0 - w_pure[..., None]) + pure[..., :3].astype(np.float32) * w_pure[..., None]
        # Alpha: in upper region prefer pure silhouette (drops blurry face/collar ghosts!)
        upper_zone = np.clip((680.0 - ys) / 140.0, 0.0, 1.0)[:, None]
        a_upper = pa
        a_lower = np.maximum(oa, pa * t_pure)
        a_mix = a_upper * upper_zone + a_lower * (1.0 - upper_zone)

        out[..., :3] = np.clip(rgb_mix, 0, 255)
        out[..., 3] = np.clip(a_mix * 255.0, 0, 255)
        # Also clean faint inner vertical halo edge along the cut boundary
        if name == "後髪右束":
            # right edge is inner cut
            xr = np.arange(w, dtype=np.float32)[None, :]
            # only taper very close to the pure inner face zone (x+w is near center 1068)
            inner_fade = np.clip((w - 1 - xr) / 6.0, 0.0, 1.0)
            out[..., 3] *= np.where(upper_zone > 0.2, 1.0, inner_fade + (1.0 - inner_fade) * 0.5)
        else:
            xl = np.arange(w, dtype=np.float32)[None, :]
            inner_fade = np.clip(xl / 6.0, 0.0, 1.0)
            out[..., 3] *= np.where(upper_zone > 0.2, 1.0, inner_fade + (1.0 - inner_fade) * 0.5)

        res = out.astype(np.uint8)
        res = _harmonize_hair_tone(res, strength=0.18)
        updates[name] = res

    # 3. 前髪: clean blend of current artist-corrected front hair + pure head/front hair.png
    #    Removes double-arch crown halo, softens harsh black/white spikes, keeps fine wispy bangs
    Lf = by_name["前髪"]
    xf, yf, wf, hf = Lf["x"], Lf["y"], Lf["w"], Lf["h"]
    orig_f = _dec_tex(payload, Lf)
    pure_f = fh_2k[yf : yf + hf, xf : xf + wf].copy()

    # Use pure_f's clean alpha inside the crown band to eliminate the double-arch halo & detached flecks
    pa = pure_f[..., 3].astype(np.float32) / 255.0
    oa = orig_f[..., 3].astype(np.float32) / 255.0
    # Slight dilation on pure_f alpha to keep fine crisp outer tips
    pa_dil = cv2.dilate(pa, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # Restrict orig_f to stay within pure_f's silhouette (kills floating crown arches/halos!)
    clean_a = np.minimum(oa, np.clip(pa_dil * 1.15, 0.0, 1.0))
    # Where pure_f is strongly opaque, prefer sharper strand texture with subtle blend of orig_f
    # (60% pure_f for silky V5-like pearlescent flow, 40% orig_f for fine DreamShaper crispness)
    blend_rgb = (
        pure_f[..., :3].astype(np.float32) * 0.62
        + orig_f[..., :3].astype(np.float32) * 0.38
    )
    out_f = np.zeros_like(orig_f)
    # Use clean alpha where orig_f exists, or pure_f where strong
    final_a = np.maximum(clean_a, pa * 0.96)
    # Kill tiny isolated alpha flecks < 20 px
    mask_u8 = (final_a > 0.12).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask_u8, 8)
    keep = np.zeros_like(mask_u8, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 35:
            keep |= (lbl == i)
    final_a = np.where(keep, final_a, 0.0)

    out_f[..., :3] = np.clip(blend_rgb, 0, 255).astype(np.uint8)
    out_f[..., 3] = np.clip(final_a * 255.0, 0, 255).astype(np.uint8)
    out_f = _decontaminate_silver_edge(out_f, edge_px=3)
    out_f = _harmonize_hair_tone(out_f, strength=0.20)
    updates["前髪"] = out_f

    return updates


# ------------------------------------------------------------------ FACE (Celeste ref)
def _ss_rgba(w: int, h: int, ss: int = 4) -> np.ndarray:
    return np.zeros((h * ss, w * ss, 4), np.float32)


def _down_rgba(canvas: np.ndarray, w: int, h: int) -> np.ndarray:
    u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(u8, "RGBA").resize((w, h), Image.LANCZOS)).copy()


def _paint_sclera(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Crisp almond-shaped sclera matching Celeste's clean [21]/[29] style."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Normalized coords in [-1, 1] x [-1, 1], with slight upward outer slant
    nx = (xx - W * 0.5) / (W * 0.45)
    # side='R' is viewer's left (outer corner is left, nx=-1); 'L' outer corner is right (nx=+1)
    outer = -nx if side == "R" else nx
    # Almond contour: slightly flatter bottom, arched upper lid
    top = -0.82 - 0.14 * np.clip(outer, -1, 1)
    bot = 0.76 - 0.16 * np.clip(outer, -1, 1)
    arch = np.clip(1.0 - nx * nx, 0.0, 1.0)
    y_top = top * (arch ** 0.55)
    y_bot = bot * (arch ** 0.62)
    ny = (yy - H * 0.50) / (H * 0.44)

    # Signed distance inside almond
    inside = (np.abs(nx) < 1.0) & (ny >= y_top) & (ny <= y_bot)
    d_top = (ny - y_top) / np.maximum(0.08, y_bot - y_top)
    d_bot = (y_bot - ny) / np.maximum(0.08, y_bot - y_top)
    d_edge = np.minimum(np.minimum(d_top, d_bot), (1.0 - np.abs(nx)) * 2.2)
    alpha = np.clip(d_edge / 0.12, 0.0, 1.0) * inside.astype(np.float32)

    # Warm ivory sclera with subtle cool-mauve upper lid cast shadow (like Celeste)
    base_col = np.array([244.0, 239.0, 242.0], np.float32)
    shadow_col = np.array([186.0, 168.0, 176.0], np.float32)
    sh = np.clip(1.0 - d_top / 0.42, 0.0, 1.0) ** 1.3
    # Subtle corner tint
    corner = np.clip((np.abs(nx) - 0.62) / 0.38, 0.0, 1.0) * 0.35
    sh = np.clip(sh * 0.85 + corner, 0.0, 1.0)
    col = base_col[None, None, :] * (1.0 - sh[..., None]) + shadow_col[None, None, :] * sh[..., None]

    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = col
    out[..., 3] = alpha * 255.0
    return _down_rgba(out, w, h)


def _paint_iris(w: int, h: int, ss: int = 4) -> np.ndarray:
    """Luminous silver-lavender iris matching Claymore's source palette with
    Celeste-level layered crispness (limbal ring, gradient, radial fibers, inner glow)."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * 0.5, H * 0.52
    rx, ry = W * 0.38, H * 0.41
    dx, dy = (xx - cx) / rx, (yy - cy) / ry
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    alpha = np.clip((1.0 - r) / 0.06, 0.0, 1.0)
    # Base luminous silver-lavender vertical gradient
    v = np.clip((dy + 1.0) * 0.5, 0.0, 1.0)
    top_col = np.array([104.0, 90.0, 108.0], np.float32)     # cool smoky plum under lash
    mid_col = np.array([196.0, 184.0, 198.0], np.float32)    # pearlescent lavender-silver
    bot_col = np.array([236.0, 228.0, 238.0], np.float32)    # ethereal pale inner glow
    col = np.where(
        v[..., None] < 0.48,
        top_col + (mid_col - top_col) * (v[..., None] / 0.48),
        mid_col + (bot_col - mid_col) * ((v[..., None] - 0.48) / 0.52),
    )

    # Subtle radial iris fibers
    fib = (
        0.5 * np.sin(ang * 19.0)
        + 0.3 * np.sin(ang * 31.0 + 1.1)
        + 0.2 * np.cos(ang * 11.0 - 0.5)
    )
    fib_w = np.clip(1.0 - np.abs(r - 0.58) / 0.35, 0.0, 1.0)
    col += (fib * fib_w * 11.0)[..., None]

    # Soft lower inner-glow crescent (matches Celeste's layered depth)
    glow = np.exp(-(((dx) / 0.52) ** 2 + ((dy - 0.46) / 0.28) ** 2))
    col = col * (1.0 - glow[..., None] * 0.42) + np.array([248.0, 244.0, 250.0]) * (glow[..., None] * 0.42)

    # Rich dark smoky limbal ring (gives ethereal pale eyes definition)
    ring = np.clip((r - 0.68) / 0.24, 0.0, 1.0) ** 1.15
    ring_col = np.array([42.0, 32.0, 46.0], np.float32)
    col = col * (1.0 - ring[..., None] * 0.92) + ring_col * (ring[..., None] * 0.92)

    # Soft upper lash cast shadow band
    lid_sh = np.clip((-dy - 0.18) / 0.62, 0.0, 1.0)
    col = col * (1.0 - lid_sh[..., None] * 0.52)

    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = col
    out[..., 3] = alpha * 255.0
    return _down_rgba(out, w, h)


def _paint_pupil(w: int, h: int, ss: int = 4) -> np.ndarray:
    """Soft, clean elliptical pupil centered in the iris."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * 0.5, H * 0.50
    rx, ry = W * 0.16, H * 0.19
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    alpha = np.clip((1.0 - r) / 0.30, 0.0, 1.0) ** 1.1
    col = np.array([56.0, 44.0, 62.0], np.float32)  # richer plum-violet pupil for crisp gaze readability
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = col
    out[..., 3] = alpha * 240.0
    return _down_rgba(out, w, h)


def _paint_highlight(w: int, h: int, ss: int = 4) -> np.ndarray:
    """Crisp dual-glint catchlight matching Celeste's [24]/[32] style."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Primary upper-left bright crisp glint
    g1 = np.exp(-(((xx - W * 0.36) / (W * 0.095)) ** 2 + ((yy - H * 0.35) / (H * 0.088)) ** 2)) ** 0.72
    # Secondary lower-right luminous glint
    g2 = np.exp(-(((xx - W * 0.65) / (W * 0.056)) ** 2 + ((yy - H * 0.63) / (H * 0.052)) ** 2)) ** 0.78
    # Soft micro-accent
    g3 = np.exp(-(((xx - W * 0.29) / (W * 0.036)) ** 2 + ((yy - H * 0.53) / (H * 0.034)) ** 2)) * 0.65
    a = np.clip(g1 * 1.0 + g2 * 0.90 + g3, 0.0, 1.0)
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = 255.0
    out[..., 3] = a * 255.0
    return _down_rgba(out, w, h)


def _paint_upper_lash(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Full, graceful, sweeping dark-fantasy winged upper lash matching Claymore's
    smoky makeup and Celeste's [27]/[35] polish."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.44)
    outer = -nx if side == "R" else nx  # +1 outer wing, -1 inner corner

    # Sweeping arch hugging the upper sclera tightly, lifting gently into winged tip
    curve_y = H * (0.58 + 0.14 * (nx * nx) - 0.10 * np.clip(outer, 0, 1.15))
    # Thick lush center-to-outer arch, tapered inner corner, feathered outer wing
    thick = H * (0.165 * np.exp(-((outer - 0.22) / 0.68) ** 2) + 0.032)
    thick *= np.clip((1.14 - outer) / 0.24, 0.0, 1.0)
    thick *= np.clip((1.06 + outer) / 0.28, 0.0, 1.0)

    dy = yy - curve_y
    band = np.exp(-((dy) / np.maximum(1.5, thick)) ** 2) * (np.abs(nx) <= 1.10)

    # Rich smoky eyeshadow halo just above outer arch
    smoke = np.exp(-(((dy + H * 0.10) / (H * 0.18)) ** 2 + ((outer - 0.32) / 0.70) ** 2)) * 0.56

    # Fine double-crease line above upper lid
    crease_y = curve_y - H * (0.24 + 0.04 * (nx * nx))
    crease = np.exp(-(((yy - crease_y) / (H * 0.034)) ** 2)) * np.clip(1.0 - np.abs(nx) / 0.85, 0.0, 1.0) * 0.48

    # Subtle feathered outer wing wisps
    wing = np.zeros_like(band)
    for k, (xo, yo, ang, ln, th) in enumerate([
        (0.76, -0.02, -0.45, 0.30, 0.040),
        (0.86, -0.08, -0.30, 0.26, 0.032),
        (0.60, 0.02, -0.58, 0.22, 0.030),
    ]):
        tx = outer - xo
        ty = (yy - curve_y) / H - yo
        # rotate along wisp angle
        ux = tx * np.cos(ang) + ty * np.sin(ang)
        uy = -tx * np.sin(ang) + ty * np.cos(ang)
        t = np.clip(ux / ln, 0.0, 1.0)
        in_w = (ux >= 0) & (ux <= ln)
        w_val = np.exp(-(uy / np.maximum(0.008, th * (1.0 - t * 0.85))) ** 2) * (1.0 - t * 0.65) * in_w
        wing = np.maximum(wing, w_val)

    lash_a = np.clip(np.maximum(band * 1.12, wing * 0.92), 0.0, 1.0)
    lash_col = np.array([42.0, 30.0, 36.0], np.float32)       # deep espresso-plum
    smoke_col = np.array([112.0, 82.0, 90.0], np.float32)     # warm smoky mauve-brown
    crease_col = np.array([124.0, 92.0, 96.0], np.float32)

    out = np.zeros((H, W, 4), np.float32)
    # Composite smoke -> crease -> lash
    a_s = smoke
    a_c = crease
    a_l = lash_a
    # Pre-multiplied simple layering
    rgb = smoke_col * a_s[..., None]
    a = a_s
    rgb = rgb * (1.0 - a_c[..., None]) + crease_col * a_c[..., None]
    a = a + a_c * (1.0 - a)
    rgb = rgb * (1.0 - a_l[..., None]) + lash_col * a_l[..., None]
    a = a + a_l * (1.0 - a)
    valid = a > 1e-4
    out[..., :3] = np.where(valid[..., None], rgb / np.maximum(1e-4, a[..., None]), 0.0)
    out[..., 3] = np.clip(a * 255.0, 0, 255)
    return _down_rgba(out, w, h)


def _paint_lower_lash(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Delicate full-width lower lash line with subtle warm-plum shading."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.44)
    outer = -nx if side == "R" else nx
    curve_y = H * (0.48 - 0.14 * (nx * nx) - 0.06 * np.clip(outer, 0, 1.0))
    thick = H * (0.095 * np.clip((outer + 0.65) / 0.85, 0.0, 1.0) * np.clip((1.05 - np.abs(nx)) / 0.28, 0.0, 1.0))
    line = np.exp(-((yy - curve_y) / np.maximum(1.2, thick)) ** 2) * (np.abs(nx) <= 1.0)
    # Soft rosy lower-lid blush shadow
    blush = np.exp(-(((yy - (curve_y + H * 0.16)) / (H * 0.26)) ** 2)) * np.clip(1.0 - np.abs(nx), 0.0, 1.0) * 0.34
    col_l = np.array([96.0, 68.0, 74.0], np.float32)
    col_b = np.array([176.0, 134.0, 138.0], np.float32)
    a = np.clip(line * 0.72 + blush * 0.75, 0.0, 1.0)
    w_l = np.clip(line / np.maximum(1e-4, line + blush), 0.0, 1.0)
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = col_l * w_l[..., None] + col_b * (1.0 - w_l[..., None])
    out[..., 3] = a * 255.0
    return _down_rgba(out, w, h)


def _paint_upper_lid_skin(w: int, h: int, skin_rgb: np.ndarray, ss: int = 4) -> np.ndarray:
    """Clean porcelain eyelid skin cover for smooth half-blink transitions."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.48)
    ny = (yy - H * 0.5) / (H * 0.48)
    ell = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip((1.0 - ell) / 0.28, 0.0, 1.0) ** 1.1
    # Slight warm lid tint toward bottom edge
    v = np.clip(ny * 0.5 + 0.5, 0.0, 1.0)
    col = skin_rgb[None, None, :] * (1.0 - 0.07 * v[..., None]) + np.array([186.0, 152.0, 156.0]) * (0.07 * v[..., None])
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = col
    out[..., 3] = alpha * 245.0
    return _down_rgba(out, w, h)


def _paint_closed_lid(w: int, h: int, side: str, skin_rgb: np.ndarray, ss: int = 4) -> np.ndarray:
    """Hand-painted-quality closed eyelid matching Celeste's [28]/[36] reference:
    soft feathered skin cover, warm-rose crease shadow, gentle blush beneath,
    and gracefully curved tapered dark winged eyelashes with individual tips."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.44)
    outer = -nx if side == "R" else nx

    # Soft feathered almond skin patch covering the full open eye aperture
    ell = np.sqrt((nx / 1.06) ** 2 + ((yy - H * 0.50) / (H * 0.48)) ** 2)
    skin_a = np.clip((1.0 - ell) / 0.26, 0.0, 1.0) ** 1.05

    # Soft curved closed lash line (gently downward smiling curve, lifting slightly at outer wing)
    curve_y = H * (0.58 + 0.08 * (1.0 - np.clip(nx * nx, 0.0, 1.0)) - 0.07 * np.clip(outer, 0.0, 1.1))

    # Warm-rose eyeshadow shading just above the closed lash line
    shadow_above = np.exp(-(((yy - (curve_y - H * 0.14)) / (H * 0.20)) ** 2)) * np.clip(1.0 - np.abs(nx) / 1.05, 0.0, 1.0)
    # Soft crease line
    crease_y = curve_y - H * (0.28 + 0.03 * (nx * nx))
    crease = np.exp(-(((yy - crease_y) / (H * 0.032)) ** 2)) * np.clip(1.0 - np.abs(nx) / 0.80, 0.0, 1.0) * 0.36
    # Subtle lower lid blush
    blush_below = np.exp(-(((yy - (curve_y + H * 0.14)) / (H * 0.18)) ** 2)) * np.clip(1.0 - np.abs(nx) / 0.95, 0.0, 1.0) * 0.28

    col_skin = skin_rgb.astype(np.float32)
    col_shadow = np.array([162.0, 128.0, 134.0], np.float32)
    col_crease = np.array([118.0, 86.0, 92.0], np.float32)
    col_lash = np.array([44.0, 32.0, 38.0], np.float32)

    rgb = col_skin[None, None, :] * (1.0 - shadow_above[..., None] * 0.36) + col_shadow * (shadow_above[..., None] * 0.36)
    rgb = rgb * (1.0 - blush_below[..., None] * 0.30) + col_shadow * (blush_below[..., None] * 0.30)
    rgb = rgb * (1.0 - crease[..., None]) + col_crease * crease[..., None]

    # Tapered closed lash curve
    thick = H * (0.068 * np.exp(-((outer - 0.16) / 0.72) ** 2) + 0.015)
    thick *= np.clip((1.08 - outer) / 0.22, 0.0, 1.0)
    thick *= np.clip((1.04 + outer) / 0.28, 0.0, 1.0)
    lash = np.exp(-((yy - curve_y) / np.maximum(1.3, thick)) ** 2) * (np.abs(nx) <= 1.08)

    # Fine delicate downward-curled individual lash wisps along outer half
    wisps = np.zeros_like(lash)
    for xo, ang, ln, th in [
        (0.10, 1.25, 0.13, 0.022),
        (0.30, 1.08, 0.15, 0.024),
        (0.50, 0.90, 0.17, 0.026),
        (0.70, 0.68, 0.20, 0.028),
        (0.86, 0.42, 0.22, 0.026),
    ]:
        y0 = H * (0.58 + 0.08 * (1.0 - xo * xo) - 0.07 * xo)
        tx = outer - xo
        ty = (yy - y0) / H
        ux = tx * np.cos(ang) + ty * np.sin(ang)
        uy = -tx * np.sin(ang) + ty * np.cos(ang)
        t = np.clip(ux / ln, 0.0, 1.0)
        in_w = (ux >= 0) & (ux <= ln)
        wv = np.exp(-(uy / np.maximum(0.007, th * (1.0 - t * 0.85))) ** 2) * (1.0 - t * 0.55) * in_w
        wisps = np.maximum(wisps, wv)

    lash_a = np.clip(np.maximum(lash * 1.10, wisps * 0.90), 0.0, 1.0)
    rgb = rgb * (1.0 - lash_a[..., None]) + col_lash * lash_a[..., None]
    final_a = np.maximum(skin_a, lash_a * 0.96)

    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = np.clip(rgb, 0, 255)
    out[..., 3] = np.clip(final_a * 255.0, 0, 255)
    return _down_rgba(out, w, h)


def _paint_under_jaw(w: int, h: int, skin_rgb: np.ndarray, ss: int = 4) -> np.ndarray:
    """Clean sculpted crescent chin shadow matching Celeste's [18] geometry."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.48)
    ny = yy / max(1.0, H)
    # V-shaped chin shadow crescent hugging beneath the jawline (pointing DOWN at chin center)
    top = 0.56 - 0.46 * (nx * nx)
    bot = 0.90 - 0.54 * (nx * nx)
    inside = (np.abs(nx) < 0.96) & (ny >= top) & (ny <= bot)
    d = np.minimum((ny - top) / np.maximum(0.06, bot - top), (bot - ny) / np.maximum(0.06, bot - top))
    side_fade = np.clip((0.96 - np.abs(nx)) / 0.24, 0.0, 1.0)
    alpha = np.clip(d / 0.28, 0.0, 1.0) * side_fade * inside.astype(np.float32) * 0.58
    col = np.clip(skin_rgb * 0.52 + np.array([18.0, 2.0, 6.0]), 0, 255)
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = col
    out[..., 3] = alpha * 255.0
    return _down_rgba(out, w, h)


def _clean_face_base(face_tex: np.ndarray) -> np.ndarray:
    """Inpaint out baked static eyes/sclera/irises inside the eye sockets of 輪郭ベース
    so blinking, gaze tracking, and half-blink show ZERO ghosted double-vision eyes!
    Preserves sculpted jawline, nose highlight, blush, brows, and lips."""
    out = face_tex.copy()
    h, w = out.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    # Exact eye socket polygons + outer temple smudge cleanup in 輪郭ベース local space
    # Right eye (viewer's left): x=20..68, y=88..112
    pts_r = np.array([[19, 90], [45, 88], [67, 94], [67, 110], [46, 112], [21, 110]], np.int32)
    # Left eye (viewer's right): x=108..158, y=88..112
    pts_l = np.array([[108, 94], [131, 88], [158, 90], [156, 110], [131, 112], [109, 110]], np.int32)
    cv2.fillPoly(mask, [pts_r, pts_l], 255)

    # Also clean residual semicircular hairline smudge on the upper forehead center (x=66..112, y=14..54)
    # so zero pale/grey parting mark shows beneath 前髪 (like Celeste's clean forehead base!)
    fh_mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(fh_mask, (89, 34), (24, 20), 0, 0, 360, 255, -1)
    fh_mask = (fh_mask > 0) & (out[..., 3] > 80)
    skin_sample = out[62:78, 72:106, :3][out[62:78, 72:106, 3] > 200]
    skin_col = np.median(skin_sample, axis=0).astype(np.float32)
    fh_soft = cv2.GaussianBlur(fh_mask.astype(np.float32), (0, 0), 4.0)[..., None]
    out[..., :3] = np.clip(
        out[..., :3].astype(np.float32) * (1.0 - fh_soft * 0.92) + skin_col[None, None, :] * (fh_soft * 0.92),
        0, 255,
    ).astype(np.uint8)

    # Sample local eyelid skin around each socket (slightly blurred) and blend cleanly via Telea + feather
    inpainted = cv2.inpaint(out[..., :3], mask, 7, cv2.INPAINT_TELEA)
    # Smooth inside socket so there are no residual mottled pupil pixels
    smooth = cv2.GaussianBlur(inpainted, (0, 0), 3.0)
    soft_m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 2.2)[..., None]
    out[..., :3] = np.clip(
        out[..., :3].astype(np.float32) * (1.0 - soft_m) + smooth.astype(np.float32) * soft_m,
        0, 255,
    ).astype(np.uint8)
    return out


def _paint_high_contrast_mouth(tex: np.ndarray, mapping: dict) -> np.ndarray:
    """High-contrast anatomical mouth interior strictly within p2lMouth UV rest coverage,
    matching Celeste's crisp teeth/tongue/cavity readability."""
    cov = mapping["mask"]
    if cov.sum() < 20:
        return tex
    rx, ry = mapping["rx"], mapping["ry"]
    x0, x1 = rx[cov].min(), rx[cov].max()
    y0, y1 = ry[cov].min(), ry[cov].max()
    u = (rx - x0) / max(1e-6, x1 - x0)
    v = (ry - y0) / max(1e-6, y1 - y0)
    u0 = np.nan_to_num(u)
    v0 = np.nan_to_num(v)
    h, w = tex.shape[:2]

    # Deep rich warm plum-rose cavity for strong contrast against bright ivory teeth
    col = np.broadcast_to(np.array([44.0, 14.0, 18.0], np.float32), (h, w, 3)).copy()
    shade = (0.62 + 0.38 * v0)[..., None]
    col *= shade

    # Tongue (crisp rounded boundary, warm rose-pink)
    td = ((u0 - 0.5) / 0.36) ** 2 + ((v0 - 0.74) / 0.28) ** 2
    tm = np.clip((1.0 - td) / 0.14, 0.0, 1.0) * cov
    tongue_col = np.array([186.0, 82.0, 92.0], np.float32)
    tongue_hi = np.exp(-(((u0 - 0.48) / 0.20) ** 2 + ((v0 - 0.66) / 0.12) ** 2))
    t_rgb = tongue_col[None, None, :] + np.array([34.0, 26.0, 26.0]) * tongue_hi[..., None]
    col = col * (1.0 - tm[..., None]) + t_rgb * tm[..., None]

    # Upper teeth row: smooth anti-aliased curved ivory arch with subtle soft shading
    tb = 0.40 - 0.03 * ((u0 - 0.5) * 2.0) ** 2
    tooth_edge = np.clip((tb - v0) / 0.075, 0.0, 1.0) * cov
    # Slightly taper outer corners so there is no dark corner speckling
    corner_fade = np.clip(1.0 - (np.abs(u0 - 0.5) * 2.0 - 0.72) / 0.28, 0.0, 1.0)
    tooth_edge *= corner_fade
    teeth_col = np.array([248.0, 242.0, 236.0], np.float32)
    side_sh = (1.0 - 0.24 * ((u0 - 0.5) * 2.0) ** 2)[..., None]
    # Subtle soft scalloped vertical shading between teeth (anti-aliased, never harsh black bars)
    sep_soft = (1.0 - np.abs(np.sin(u0 * np.pi * 6.0))) ** 6.0
    t_shade = side_sh * (1.0 - 0.14 * sep_soft[..., None] * np.clip((v0 - 0.14) / 0.26, 0.0, 1.0)[..., None])
    col = col * (1.0 - tooth_edge[..., None]) + (teeth_col * t_shade) * tooth_edge[..., None]
    # Soft curved shadow right below teeth arch
    gum_line = np.exp(-(((v0 - (tb + 0.03)) / 0.042) ** 2)) * cov * corner_fade
    col *= (1.0 - 0.48 * gum_line[..., None])

    # Soft lower lip inner edge (clean rounded contour, no harsh line)
    gum_bot = np.clip((v0 - 0.86) / 0.12, 0.0, 1.0) * cov
    col = col * (1.0 - gum_bot[..., None] * 0.64) + np.array([156.0, 82.0, 86.0]) * (gum_bot[..., None] * 0.64)

    out = tex.copy()
    out[..., :3][cov] = np.clip(col[cov], 0, 255).astype(np.uint8)
    return out


# ------------------------------------------------------------------ BUILD
def _build_upgraded_bundle(src_k2d: Path, dst_k2d: Path, char_dir: Path) -> dict:
    raw, jl, model = read_bundle(src_k2d)
    payload = raw[8 + jl :]

    # Sample face porcelain skin color from 輪郭ベース forehead
    face_L = next(L for L in model["layers"] if L["name"] == "輪郭ベース")
    face_tex = _dec_tex(payload, face_L)
    fa = face_tex[..., 3] > 200
    skin_samples = face_tex[62:78, 72:106, :3][fa[62:78, 72:106]]
    skin_rgb = np.median(skin_samples, axis=0).astype(np.float32)

    # 1. Hair updates (V5 pure back hair + clean front hair)
    hair_updates = build_pure_hair_layers(model, payload, char_dir)

    # 2. Facial part replacements (exact coordinates in K2D canvas space!)
    #    輪郭ベース origin = (934, 80)
    #    Right eye (viewer's left) iris center in face local = (47, 100) -> canvas (981, 180)
    #    Left eye (viewer's right) iris center in face local = (129, 100) -> canvas (1063, 180)
    fx, fy = face_L["x"], face_L["y"]
    face_updates: dict[str, tuple[np.ndarray, int, int]] = {}
    face_updates["輪郭ベース"] = (_clean_face_base(face_tex), fx, fy)

    eye_cfg = [
        ("R", fx + 46, fy + 100),  # canvas (980, 180)
        ("L", fx + 130, fy + 100), # canvas (1064, 180)
    ]
    for side, cx, cy in eye_cfg:
        # Sclera: 44x19 centered on eye opening
        sw, sh = 44, 19
        face_updates[f"白目{side}"] = (_paint_sclera(sw, sh, side), cx - sw // 2, cy - sh // 2)
        # Iris base: 24x22 centered on iris (fits nicely inside almond sclera)
        iw, ih = 24, 22
        face_updates[f"瞳ベース{side}"] = (_paint_iris(iw, ih), cx - iw // 2, cy - ih // 2)
        # Pupil: 24x22 centered identically
        face_updates[f"瞳孔{side}"] = (_paint_pupil(iw, ih), cx - iw // 2, cy - ih // 2)
        # Highlight: 24x22 centered identically
        face_updates[f"ハイライト1{side}"] = (_paint_highlight(iw, ih), cx - iw // 2, cy - ih // 2)
        # Upper lash: 56x24 hugging the top sclera arch tightly
        ulw, ulh = 56, 24
        face_updates[f"上まつ毛{side}"] = (_paint_upper_lash(ulw, ulh, side), cx - ulw // 2, cy - ulh // 2 - 4)
        # Lower lash: 44x16 beneath eye
        llw, llh = 44, 16
        face_updates[f"下まつ毛{side}"] = (_paint_lower_lash(llw, llh, side), cx - llw // 2, cy - llh // 2 + 8)
        # Upper eyelid skin cover (parked cleanly above eye at rest; glides down during half-blink)
        uw, uh = 50, 18
        face_updates[f"上まぶた肌{side}"] = (_paint_upper_lid_skin(uw, uh, skin_rgb), cx - uw // 2, cy - uh // 2 - 14)
        # Painted closed eyelid (for eyeOpen = 0)
        cw, ch = 54, 30
        face_updates[f"閉じ目{side}"] = (_paint_closed_lid(cw, ch, side, skin_rgb), cx - cw // 2, cy - ch // 2 - 1)

    # Under-jaw shadow crescent (clean, sculpted)
    jw, jh = 116, 48
    face_updates["顎裏"] = (_paint_under_jaw(jw, jh, skin_rgb), 965, 268)

    # 3. High-contrast mouth interior (口P2L_0)
    mouth_updates: dict[str, np.ndarray] = {}
    meshes = (model.get("p2lMouth") or {}).get("meshes") or []
    if meshes:
        ms0 = meshes[0]
        m_name = ms0.get("tex")
        m_L = next((L for L in model["layers"] if L["name"] == m_name), None)
        if m_L is not None:
            m_tex = _dec_tex(payload, m_L)
            mapping = uv_rest_map(
                _dec_f32(ms0["uv"]).reshape(-1, 2),
                _dec_f32(ms0["rest"]).reshape(-1, 2),
                _dec_u16(ms0["idx"]),
                (m_tex.shape[1], m_tex.shape[0]),
            )
            mouth_updates[m_name] = _paint_high_contrast_mouth(m_tex, mapping)

    # Rebuild payload with updated textures, preserving every untouched layer byte-identically
    new_payload = bytearray()
    updated_layers = []
    for L in model["layers"]:
        NL = dict(L)
        name = NL["name"]
        if name in hair_updates:
            png = _enc_png(hair_updates[name])
            NL["w"] = int(hair_updates[name].shape[1])
            NL["h"] = int(hair_updates[name].shape[0])
            updated_layers.append(name)
        elif name in face_updates:
            tex, nx, ny = face_updates[name]
            png = _enc_png(tex)
            NL["x"], NL["y"] = int(nx), int(ny)
            NL["w"], NL["h"] = int(tex.shape[1]), int(tex.shape[0])
            updated_layers.append(name)
        elif name in mouth_updates:
            png = _enc_png(mouth_updates[name])
            NL["w"] = int(mouth_updates[name].shape[1])
            NL["h"] = int(mouth_updates[name].shape[0])
            updated_layers.append(name)
        else:
            png = payload[L["off"] : L["off"] + L["len"]]
        NL["off"] = len(new_payload)
        NL["len"] = len(png)
        new_payload.extend(png)
        # Update model layer entry
        L.clear()
        L.update(NL)

    # Enable corneal gloss & keep Celeste-level tuning
    model["cornealGloss"] = True
    model["paintedBlink"] = True
    model["browAmp"] = 15

    write_bundle(dst_k2d, model, bytes(new_payload))
    return {
        "updated_layers": updated_layers,
        "count": len(updated_layers),
        "skin_rgb": skin_rgb.round(1).tolist(),
        "dst": str(dst_k2d),
    }


def _render_preview_sheet(before_k2d: Path, after_k2d: Path, out_path: Path) -> None:
    """Render side-by-side composite A/B (open eyes + closed blink + hair) at 3x zoom."""
    def comp(k2d: Path, show_blink: bool = False) -> Image.Image:
        raw, jl, m = read_bundle(k2d)
        payload = raw[8 + jl :]
        canvas = Image.new("RGBA", (2048, 2048), (30, 32, 40, 255))
        for L in m["layers"]:
            n = L["name"]
            if L.get("hidden") or n.startswith("口P2L_"):
                continue
            if not show_blink and (n.startswith("閉じ目") or n.startswith("上まぶた肌")):
                continue
            if show_blink and any(n.startswith(p) for p in ("白目", "瞳ベース", "瞳孔", "ハイライト1")):
                continue
            if L["x"] + L["w"] < 700 or L["x"] > 1360 or L["y"] + L["h"] < 0 or L["y"] > 500:
                continue
            im = Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
            canvas.alpha_composite(im, (L["x"], L["y"]))
        # Crop head + upper hair
        return canvas.crop((840, 0, 1200, 380)).resize((360, 380), Image.LANCZOS)

    b_open = comp(before_k2d, False)
    a_open = comp(after_k2d, False)
    b_blink = comp(before_k2d, True)
    a_blink = comp(after_k2d, True)

    sheet = Image.new("RGBA", (360 * 4 + 30, 420), (20, 22, 28, 255))
    d = ImageDraw.Draw(sheet)
    panels = [
        ("BEFORE (Open)", b_open),
        ("AFTER (Open)", a_open),
        ("BEFORE (Blink)", b_blink),
        ("AFTER (Blink)", a_blink),
    ]
    for i, (lbl, im) in enumerate(panels):
        x = i * 370
        sheet.alpha_composite(im, (x, 30))
        d.text((x + 10, 8), lbl, fill=(240, 244, 252, 255))
    sheet.convert("RGB").save(out_path)


def _render_part_sheet(k2d: Path, out_path: Path) -> None:
    """Render zoomed contact sheet of the upgraded individual parts."""
    raw, jl, m = read_bundle(k2d)
    payload = raw[8 + jl :]
    names = [
        "後頭部", "後髪右束", "後髪左束", "前髪",
        "輪郭ベース", "顎裏", "白目R", "瞳ベースR",
        "瞳孔R", "ハイライト1R", "上まつ毛R", "下まつ毛R",
        "閉じ目R", "上まぶた肌R", "閉じ目L", "口P2L_0",
    ]
    by_name = {L["name"]: L for L in m["layers"]}
    cols, cell = 4, 220
    rows = (len(names) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * cell, rows * cell), (32, 34, 42, 255))
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(names):
        if name not in by_name:
            continue
        L = by_name[name]
        r, c = divmod(i, cols)
        x0, y0 = c * cell, r * cell
        im = Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
        # Checker background inside cell
        aw, ah = cell - 16, cell - 36
        for cy in range(0, ah, 16):
            for cx in range(0, aw, 16):
                col = (54, 56, 64, 255) if ((cx // 16 + cy // 16) % 2 == 0) else (42, 44, 50, 255)
                draw.rectangle([x0 + 8 + cx, y0 + 28 + cy, min(x0 + 8 + aw, x0 + 8 + cx + 16), min(y0 + 28 + ah, y0 + 28 + cy + 16)], fill=col)
        s = min(aw / max(1, im.width), ah / max(1, im.height))
        nw, nh = max(1, int(im.width * s)), max(1, int(im.height * s))
        rim = im.resize((nw, nh), Image.LANCZOS)
        sheet.alpha_composite(rim, (x0 + 8 + (aw - nw) // 2, y0 + 28 + (ah - nh) // 2))
        draw.text((x0 + 6, y0 + 6), f"{name} ({L['w']}x{L['h']})", fill=(235, 240, 250, 255))
    sheet.convert("RGB").save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--src", type=Path, default=None, help="Override source k2d bundle")
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()
    if not (args.stage or args.apply):
        ap.error("pass --stage or --apply")

    char_dir = OUT / CID
    k2d = char_dir / f"{CID}.k2d"
    src_k2d = args.src or k2d
    staged = char_dir / f"{CID}.upgraded.k2d"
    prev_dir = args.preview_dir or (char_dir / "upgrade_v2")
    prev_dir.mkdir(parents=True, exist_ok=True)

    info = _build_upgraded_bundle(src_k2d, staged, char_dir)
    _render_preview_sheet(src_k2d, staged, prev_dir / "ab_open_blink.png")
    _render_part_sheet(staged, prev_dir / "upgraded_parts.png")
    info["ab_sheet"] = str(prev_dir / "ab_open_blink.png")
    info["parts_sheet"] = str(prev_dir / "upgraded_parts.png")

    if args.apply:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bak = k2d.with_name(f"{CID}.k2d.pre_upgradev2_{stamp}")
        shutil.copy2(k2d, bak)
        shutil.copy2(staged, k2d)
        sha = hashlib.sha256(k2d.read_bytes()).hexdigest()[:10]
        mp = STUDIO / CID / "character.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.setdefault("rig", {})["sha256"] = sha
        m.setdefault("history", []).append({
            "stage": "claymore_upgrade_v2",
            "when": stamp,
            "sha256": sha,
            "layers_updated": info["count"],
        })
        mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        subprocess.run(
            [sys.executable, str(SCRIPTS / "studio.py"), "register", CID],
            cwd=str(LAB), capture_output=True, text=True, timeout=600,
        )
        info.update({"applied": True, "backup": str(bak), "sha256": sha})
    else:
        info["applied"] = False

    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
