"""Clean Claymore's isolated face-base (`輪郭ベース`), promote `眉R`/`眉L` from
mislabeled shoulder-armor layers into real animated eyebrow layers (baking the
armor pixels cleanly onto `上衣`), and rebuild her eyes at 4x supersampling to
match her original source artwork (narrower, relaxed, velvety lashes, luminous
pale silver-lavender irises).

Preserves Claymore's restored DreamShaper 0.65 pure hair, mouth `口P2L_0..3`,
body armor, and `cornealGloss: true`.

Usage:
  python scripts/claymore_face_eye_rebuild.py          # stage + A/B PNG
  python scripts/claymore_face_eye_rebuild.py --apply  # backup, promote, register, regen expr & sheets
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

CDIR = LAB / "outputs" / "studio" / "claymore"
STUDIO_JSON = LAB / "studio" / "claymore" / "character.json"


def _dec_tex(payload: bytes, L: dict) -> np.ndarray:
    return np.asarray(
        Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
    ).copy()


def _enc_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _down_rgba(canvas: np.ndarray, w: int, h: int) -> np.ndarray:
    u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(u8, "RGBA").resize((w, h), Image.Resampling.LANCZOS)).copy()


def _bake_armor_onto_torso(model: dict, payload: bytes) -> tuple[np.ndarray, dict]:
    """Composite shoulder-armor pixels sitting inside mislabeled `眉R`/`眉L` layers
    directly onto `上衣` at exact canvas coordinates so zero armor pixels are lost."""
    by = {L["name"]: L for L in model["layers"]}
    tL = by["上衣"]
    torso = Image.fromarray(_dec_tex(payload, tL), "RGBA")
    for nm in ("眉R", "眉L"):
        bL = by[nm]
        arm = Image.fromarray(_dec_tex(payload, bL), "RGBA")
        dx, dy = bL["x"] - tL["x"], bL["y"] - tL["y"]
        torso.alpha_composite(arm, (dx, dy))
    return np.asarray(torso).copy(), tL


def _clean_face_base(cur_fb: np.ndarray, src_2k: np.ndarray, fb_box: dict) -> np.ndarray:
    """Create a 100% pure, hair-free, brow-free, eye-free porcelain skin oval
    preserving Claymore's original jawline, chin, lips, nose highlight, and cheek blush."""
    fx, fy, fw, fh = fb_box["x"], fb_box["y"], fb_box["w"], fb_box["h"]
    out = cur_fb.copy().astype(np.float32)

    # Smooth oval face silhouette mask (eliminates ragged white hair spikes sticking out!)
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cx = fw * 0.50
    # Upper cranium oval from y=0..108, tapering cleanly down jawline to chin at y=198
    oval = ((xx - cx) / (fw * 0.415)) ** 2 + ((yy - fh * 0.34) / (fh * 0.31)) ** 2
    keep_alpha = out[..., 3] / 255.0
    # Inside upper forehead/hair zone (y < 105), clip strictly to the clean skin oval
    # so zero white hair chunks ever remain on the isolated face-base!
    oval_mask = np.clip((1.0 - oval) / 0.08, 0.0, 1.0)
    upper_t = np.clip((108.0 - yy) / 28.0, 0.0, 1.0)
    # Build smooth full forehead alpha inside oval (fills any hair gaps seamlessly)
    new_a = oval_mask * upper_t + keep_alpha * (1.0 - upper_t)
    # Also softly keep pure lower face silhouette (below y=108, keep existing chin/jaw)
    # Trim stray outer hair side-spikes near temples (y=60..118, |x-cx| > 0.39*fw)
    side_clip = np.clip((fw * 0.425 - np.abs(xx - cx)) / 6.0, 0.0, 1.0)
    temple_zone = np.clip((125.0 - yy) / 20.0, 0.0, 1.0)
    new_a = new_a * (side_clip * temple_zone + (1.0 - temple_zone))
    # Ensure bottom chin tip stays crisp and no stray neck/hair edge remains
    out[..., 3] = np.clip(new_a * 255.0, 0, 255)

    # Reconstruct clean porcelain-rose skin gradient across the ENTIRE upper region
    # (forehead, temples, brows, and eye sockets: y_local = 0..118)
    # Sampled directly from Claymore's own source face:
    forehead_rgb = np.array([196.0, 176.0, 180.0], np.float32)   # subtle hair-part shadow tone
    bridge_rgb = np.array([208.0, 185.0, 190.0], np.float32)     # nose bridge / brow center
    temple_rgb = np.array([190.0, 172.0, 176.0], np.float32)     # subtle cool outer shading
    cheek_rgb = np.array([199.0, 172.0, 174.0], np.float32)      # warm rose-mauve cheek tone

    # Base vertical + radial 3D porcelain shading
    vn = np.clip(yy / 118.0, 0.0, 1.0)
    rn = np.clip(np.abs(xx - cx) / (fw * 0.42), 0.0, 1.0) ** 1.45
    center_col = forehead_rgb[None, None, :] * (1.0 - vn[..., None]) + bridge_rgb[None, None, :] * vn[..., None]
    edge_col = temple_rgb[None, None, :] * (1.0 - vn[..., None]) + cheek_rgb[None, None, :] * vn[..., None]
    clean_skin = center_col * (1.0 - rn[..., None] * 0.85) + edge_col * (rn[..., None] * 0.85)

    # Subtle soft warm blush glow on lower upper-cheek band (y=102..126) for natural transition
    blush = np.exp(-0.5 * (((xx - cx) / (fw * 0.36)) ** 2 + ((yy - 118.0) / 14.0) ** 2))
    clean_skin[..., 0] += blush * 3.0
    clean_skin[..., 1] -= blush * 3.5
    clean_skin[..., 2] -= blush * 2.0

    # Smooth feather mask replacing ALL hair, brows, and old blurry eye-wipe smears
    # Full replacement y_local = 0..108, smooth feather down to y_local = 122
    rep = np.clip((122.0 - yy) / 16.0, 0.0, 1.0)
    # Keep nose bridge highlight untouched at center (x=cx±12, y>114)
    nose_keep = np.exp(-0.5 * (((xx - cx) / 14.0) ** 2 + ((yy - 134.0) / 18.0) ** 2))
    rep = np.clip(rep * (1.0 - 0.85 * nose_keep), 0.0, 1.0)

    # Also remove any faint white hair streaks right outside the eye corners (y=100..136)
    lum_cur = out[..., :3].mean(axis=2)
    is_hair_side = (yy < 138) & (np.abs(xx - cx) > fw * 0.33) & (lum_cur > 185)
    rep = np.where(is_hair_side, np.maximum(rep, 0.92), rep)

    # Add gentle ultra-fine organic luminance variance so the skin never looks flat/plastic
    rng = np.random.default_rng(42)
    grain = cv2.GaussianBlur(rng.normal(0.0, 1.1, (fh, fw)).astype(np.float32), (0, 0), 1.2)
    clean_skin += grain[..., None]

    out[..., :3] = out[..., :3] * (1.0 - rep[..., None]) + clean_skin * rep[..., None]

    # Subtle edge anti-halo darkening match along outer jaw silhouette (keep natural ink)
    out[..., :3] = np.clip(out[..., :3], 0, 255)
    return out.astype(np.uint8)


def _paint_brow(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Composed, slightly downward-slanted inner smoky ash-taupe brow matching Claymore."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / max(1.0, W - 1.0)
    t = (1.0 - u) if side == "R" else u  # 0=inner, 1=outer
    # Slight poised downward angle inward (t=0 lower, gently rises toward outer tail t=0.80)
    y_mid = H * (0.74 - 0.36 * np.clip(t, 0, 0.80) + 0.16 * np.clip((t - 0.80) / 0.20, 0, 1))
    thick = H * (0.28 * (1.0 - 0.52 * (t ** 1.30)))
    end_fade = np.clip(np.minimum(t / 0.09, (1.0 - t) / 0.16), 0.0, 1.0)
    d = np.abs(yy - y_mid) / np.maximum(1.0, thick)
    alpha = np.clip((1.0 - d) / 0.36, 0.0, 1.0) * end_fade

    col_in = np.array([42.0, 30.0, 34.0], np.float32)
    col_out = np.array([78.0, 62.0, 68.0], np.float32)
    col = col_in[None, None, :] * (1.0 - t[..., None] * 0.50) + col_out[None, None, :] * (t[..., None] * 0.50)
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = col
    out[..., 3] = alpha * 246.0
    return _down_rgba(out, w, h)


def _paint_sclera(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Narrower, sleeker, relaxed almond sclera matching Claymore's source eyes."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.50) / (W * 0.45)
    outer = -nx if side == "R" else nx  # +1 at outer corner, -1 at inner corner
    # Sleek, composed almond with subtle upward outer feline slant
    arch = np.clip(1.0 - nx * nx, 0.0, 1.0)
    y_top = (-0.70 - 0.16 * np.clip(outer, -1, 1)) * (arch ** 0.58)
    y_bot = (0.72 - 0.22 * np.clip(outer, -1, 1)) * (arch ** 0.66)
    ny = (yy - H * 0.50) / (H * 0.44)

    inside = (np.abs(nx) < 1.0) & (ny >= y_top) & (ny <= y_bot)
    d_top = (ny - y_top) / np.maximum(0.08, y_bot - y_top)
    d_bot = (y_bot - ny) / np.maximum(0.08, y_bot - y_top)
    d_edge = np.minimum(np.minimum(d_top, d_bot), (1.0 - np.abs(nx)) * 2.2)
    alpha = np.clip(d_edge / 0.14, 0.0, 1.0) * inside.astype(np.float32)

    base = np.array([240.0, 234.0, 238.0], np.float32)
    shadow = np.array([156.0, 138.0, 148.0], np.float32)
    sh = np.clip(1.0 - d_top / 0.48, 0.0, 1.0) ** 1.25
    corner = np.clip((np.abs(nx) - 0.58) / 0.42, 0.0, 1.0) * 0.38
    sh = np.clip(sh * 0.88 + corner, 0.0, 1.0)
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = base[None, None, :] * (1.0 - sh[..., None]) + shadow[None, None, :] * sh[..., None]
    out[..., 3] = alpha * 255.0
    return _down_rgba(out, w, h)


def _paint_iris(w: int, h: int, ss: int = 4) -> np.ndarray:
    """Ethereal luminous pale silver-lavender iris matching Claymore's iconic source eyes."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * 0.50, H * 0.50
    rx, ry = W * 0.39, H * 0.42
    dx, dy = (xx - cx) / rx, (yy - cy) / ry
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    alpha = np.clip((1.0 - r) / 0.08, 0.0, 1.0)
    v = np.clip((dy + 1.0) * 0.5, 0.0, 1.0)
    top_col = np.array([46.0, 36.0, 52.0], np.float32)      # deep smoky plum-slate upper shadow
    mid_col = np.array([136.0, 122.0, 150.0], np.float32)   # unmistakable silver-lavender iris
    bot_col = np.array([222.0, 214.0, 232.0], np.float32)   # luminous pearl inner glow
    col = np.where(
        v[..., None] < 0.46,
        top_col + (mid_col - top_col) * (v[..., None] / 0.46),
        mid_col + (bot_col - mid_col) * ((v[..., None] - 0.46) / 0.54),
    )

    # Delicate radial silver fibers
    fib = (
        0.5 * np.sin(ang * 18.0 + 0.3)
        + 0.3 * np.sin(ang * 31.0 - 0.9)
        + 0.2 * np.cos(ang * 9.0)
    )
    fib_m = np.clip((r - 0.22) / 0.22, 0.0, 1.0) * np.clip((0.92 - r) / 0.14, 0.0, 1.0)
    col += (fib * fib_m * 10.0)[..., None]

    # Crisp smoky-plum limbal ring for clear readability at stage distance
    ring = np.exp(-0.5 * ((r - 0.89) / 0.12) ** 2) * 0.86
    ring_col = np.array([38.0, 28.0, 42.0], np.float32)
    col = col * (1.0 - ring[..., None]) + ring_col[None, None, :] * ring[..., None]

    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = np.clip(col, 0, 255)
    out[..., 3] = alpha * 255.0
    return _down_rgba(out, w, h)


def _paint_pupil(w: int, h: int, ss: int = 4) -> np.ndarray:
    """Crisp readable dark plum-charcoal pupil core so gaze tracking reads clearly."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W * 0.50) / (W * 0.22)) ** 2 + ((yy - H * 0.49) / (H * 0.24)) ** 2)
    alpha = np.clip((1.0 - r) / 0.30, 0.0, 1.0) * 0.92
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = np.array([32.0, 22.0, 34.0], np.float32)
    out[..., 3] = alpha * 255.0
    return _down_rgba(out, w, h)


def _paint_highlight(w: int, h: int, ss: int = 4) -> np.ndarray:
    """Crisp dual pearl catchlights matching Claymore's luminous eye glint."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Main upper-left glint
    r1 = np.sqrt(((xx - W * 0.40) / (W * 0.115)) ** 2 + ((yy - H * 0.36) / (H * 0.105)) ** 2)
    g1 = np.clip((1.0 - r1) / 0.25, 0.0, 1.0)
    # Soft secondary lower-right rim glint
    r2 = np.sqrt(((xx - W * 0.62) / (W * 0.065)) ** 2 + ((yy - H * 0.64) / (H * 0.055)) ** 2)
    g2 = np.clip((1.0 - r2) / 0.30, 0.0, 1.0) * 0.72
    a = np.clip(g1 + g2, 0.0, 1.0)
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = 255.0
    out[..., 3] = a * 245.0
    return _down_rgba(out, w, h)


def _paint_upper_lid_skin(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Soft smoky-mauve eyelid socket shadow + delicate double-lid crease so the eyes
    sit naturally inside Claymore's porcelain face without looking pasted on."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.50) / (W * 0.48)
    outer = -nx if side == "R" else nx
    arch = np.clip(1.0 - nx * nx, 0.0, 1.0)
    # Soft ambient occlusion eyeshadow wash above upper lash
    ao_y = np.exp(-0.5 * ((yy - H * 0.72) / (H * 0.34)) ** 2)
    ao_x = np.clip(arch ** 0.55, 0.0, 1.0)
    ao_a = ao_y * ao_x * (0.48 + 0.16 * np.clip(outer, 0, 1))
    # Delicate double-lid crease
    y_crease = H * (0.48 - 0.12 * np.clip(outer, -1, 1)) - H * 0.14 * (arch ** 0.75)
    d_crease = np.abs(yy - y_crease) / max(1.0, H * 0.065)
    crease_a = np.clip((1.0 - d_crease) / 0.48, 0.0, 1.0) * (arch ** 0.75) * 0.45

    ao_col = np.array([138.0, 112.0, 120.0], np.float32)
    crease_col = np.array([96.0, 74.0, 82.0], np.float32)
    a_tot = np.clip(ao_a + crease_a, 0.0, 1.0)
    mix = crease_a / np.maximum(1e-4, a_tot)
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = ao_col[None, None, :] * (1.0 - mix[..., None]) + crease_col[None, None, :] * mix[..., None]
    out[..., 3] = a_tot * 255.0
    return _down_rgba(out, w, h)


def _paint_upper_lash(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Thick, velvety smoky dark-plum upper lash with subtle outer feline wing."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.50) / (W * 0.46)
    outer = -nx if side == "R" else nx  # +1 outer corner
    arch = np.clip(1.0 - (nx * 0.96) ** 2, 0.0, 1.0)
    # Match narrower relaxed almond curve with slight upward outer wing lift
    y_line = H * (0.64 - 0.14 * np.clip(outer, -1, 1)) - H * 0.34 * (arch ** 0.64)
    # Thick velvety upper lash (heavier on outer half like Claymore's source artwork)
    thick = H * (0.17 + 0.15 * np.clip((outer + 0.30) / 1.10, 0.0, 1.0)) * (arch ** 0.40)
    d = np.abs(yy - y_line) / np.maximum(1.2, thick)
    # Extend outer corner wing slightly
    wing_ok = np.where(outer > 0.72, np.clip((1.10 - outer) / 0.38, 0.0, 1.0), np.clip((1.02 - np.abs(nx)) / 0.15, 0.0, 1.0))
    alpha = np.clip((1.0 - d) / 0.28, 0.0, 1.0) * wing_ok
    out = np.zeros((H, W, 4), np.float32)
    # Smoky dark charcoal-plum (rich, velvety, matches source artwork)
    out[..., :3] = np.array([38.0, 26.0, 32.0], np.float32)
    out[..., 3] = alpha * 252.0
    return _down_rgba(out, w, h)


def _paint_lower_lash(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Subtle smoky lower outer lash accent."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.50) / (W * 0.45)
    outer = -nx if side == "R" else nx
    arch = np.clip(1.0 - nx * nx, 0.0, 1.0)
    y_line = H * (0.36 - 0.12 * np.clip(outer, -1, 1)) + H * 0.24 * (arch ** 0.72)
    thick = H * 0.11 * np.clip((outer + 0.45) / 1.25, 0.0, 1.0)
    d = np.abs(yy - y_line) / np.maximum(1.0, thick)
    fade = np.clip((outer + 0.25) / 0.55, 0.0, 1.0) * np.clip((1.0 - np.abs(nx)) / 0.22, 0.0, 1.0)
    alpha = np.clip((1.0 - d) / 0.42, 0.0, 1.0) * fade
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = np.array([78.0, 62.0, 70.0], np.float32)
    out[..., 3] = alpha * 190.0
    return _down_rgba(out, w, h)


def _paint_closed_lid(w: int, h: int, side: str, ss: int = 4) -> np.ndarray:
    """Crisp, relaxed gently-curved closed-lid lash stroke aligned to new eye height."""
    W, H = w * ss, h * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.50) / (W * 0.45)
    outer = -nx if side == "R" else nx
    arch = np.clip(1.0 - nx * nx, 0.0, 1.0)
    y_line = H * (0.54 - 0.06 * np.clip(outer, -1, 1)) + H * 0.18 * (arch ** 0.78)
    thick = H * (0.095 + 0.04 * np.clip((outer + 0.2) / 1.1, 0.0, 1.0)) * (arch ** 0.35)
    d = np.abs(yy - y_line) / np.maximum(1.2, thick)
    fade = np.clip((1.0 - np.abs(nx)) / 0.18, 0.0, 1.0)
    alpha = np.clip((1.0 - d) / 0.32, 0.0, 1.0) * fade
    out = np.zeros((H, W, 4), np.float32)
    out[..., :3] = np.array([48.0, 36.0, 42.0], np.float32)
    out[..., 3] = alpha * 242.0
    return _down_rgba(out, w, h)


def _rebuild_bundle(model: dict, old_payload: bytes, tex_map: dict[str, bytes], box_map: dict[str, dict]) -> tuple[dict, bytes]:
    nm = json.loads(json.dumps(model))
    parts = []
    off = 0
    for L in nm["layers"]:
        name = L.get("name", "")
        if name in box_map:
            for k, v in box_map[name].items():
                L[k] = v
        blob = tex_map[name] if name in tex_map else old_payload[L["off"] : L["off"] + L["len"]]
        L["off"] = off
        L["len"] = len(blob)
        parts.append(blob)
        off += len(blob)
    return nm, b"".join(parts)


def _composite_head(model: dict, payload: bytes, hide: set[str]) -> Image.Image:
    comp = Image.new("RGBA", (2048, 2048), (0, 0, 0, 0))
    keep = {
        "後頭部", "後髪右束", "後髪左束", "前髪", "頭飾", "頭飾_後",
        "輪郭ベース", "眉R", "眉L",
        "白目R", "瞳ベースR", "瞳孔R", "ハイライト1R", "上まぶた肌R", "上まつ毛R", "下まつ毛R",
        "白目L", "瞳ベースL", "瞳孔L", "ハイライト1L", "上まぶた肌L", "上まつ毛L", "下まつ毛L",
    }
    for L in model["layers"]:
        n = L.get("name", "")
        if n in hide or n not in keep:
            continue
        im = Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
        comp.alpha_composite(im, (int(L["x"]), int(L["y"])))
    return comp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    cur_p = CDIR / "claymore.k2d"
    raw, jl, model = read_bundle(cur_p)
    pay = raw[8 + jl :]
    by = {L["name"]: L for L in model["layers"]}
    src_2k = np.asarray(Image.open(CDIR / "rgba.png").convert("RGBA").resize((2048, 2048), Image.Resampling.LANCZOS))

    tex_map: dict[str, bytes] = {}
    box_map: dict[str, dict] = {}

    # 1. Bake shoulder armor from mislabeled 眉R/眉L onto 上衣 (0.00px shift!)
    torso_arr, _ = _bake_armor_onto_torso(model, pay)
    tex_map["上衣"] = _enc_png(torso_arr)

    # 2. Clean isolated face-base (`輪郭ベース`): pure hair-free, brow-free, eye-free porcelain oval
    fb_L = by["輪郭ベース"]
    old_fb = _dec_tex(pay, fb_L)
    new_fb = _clean_face_base(old_fb, src_2k, fb_L)
    tex_map["輪郭ベース"] = _enc_png(new_fb)

    # 3. Promote 眉R / 眉L to real animated eyebrows positioned right above Claymore's eyes!
    brow_boxes = {
        "眉R": {"x": 958, "y": 159, "w": 44, "h": 14},
        "眉L": {"x": 1042, "y": 157, "w": 44, "h": 14},
    }
    for nm, side in (("眉R", "R"), ("眉L", "L")):
        b = brow_boxes[nm]
        box_map[nm] = b
        tex_map[nm] = _enc_png(_paint_brow(b["w"], b["h"], side))

    # 4. Rebuild ALL eye layers at 4x supersampling: narrower, sleeker, relaxed,
    #    velvety dark-plum upper lashes, luminous pale silver-lavender irises!
    eye_specs = {
        "R": {"ex": 959, "ey": 173, "ew": 42, "eh": 16, "ix": 970, "iy": 171, "iw": 21, "ih": 20},
        "L": {"ex": 1043, "ey": 172, "ew": 42, "eh": 16, "ix": 1054, "iy": 170, "iw": 21, "ih": 20},
    }
    for side, sp in eye_specs.items():
        ex, ey, ew, eh = sp["ex"], sp["ey"], sp["ew"], sp["eh"]
        ix, iy, iw, ih = sp["ix"], sp["iy"], sp["iw"], sp["ih"]

        box_map[f"白目{side}"] = {"x": ex, "y": ey, "w": ew, "h": eh}
        tex_map[f"白目{side}"] = _enc_png(_paint_sclera(ew, eh, side))

        box_map[f"瞳ベース{side}"] = {"x": ix, "y": iy, "w": iw, "h": ih}
        tex_map[f"瞳ベース{side}"] = _enc_png(_paint_iris(iw, ih))

        box_map[f"瞳孔{side}"] = {"x": ix, "y": iy, "w": iw, "h": ih}
        tex_map[f"瞳孔{side}"] = _enc_png(_paint_pupil(iw, ih))

        box_map[f"ハイライト1{side}"] = {"x": ix, "y": iy, "w": iw, "h": ih}
        tex_map[f"ハイライト1{side}"] = _enc_png(_paint_highlight(iw, ih))

        box_map[f"上まぶた肌{side}"] = {"x": ex - 4, "y": ey - 13, "w": ew + 8, "h": 18}
        tex_map[f"上まぶた肌{side}"] = _enc_png(_paint_upper_lid_skin(ew + 8, 18, side))

        box_map[f"上まつ毛{side}"] = {"x": ex - 7, "y": ey - 6, "w": ew + 14, "h": 19}
        tex_map[f"上まつ毛{side}"] = _enc_png(_paint_upper_lash(ew + 14, 19, side))

        box_map[f"下まつ毛{side}"] = {"x": ex, "y": ey + 7, "w": ew, "h": 12}
        tex_map[f"下まつ毛{side}"] = _enc_png(_paint_lower_lash(ew, 12, side))

        box_map[f"閉じ目{side}"] = {"x": ex - 4, "y": ey - 4, "w": ew + 8, "h": 24}
        tex_map[f"閉じ目{side}"] = _enc_png(_paint_closed_lid(ew + 8, 24, side))

    new_m, new_pay = _rebuild_bundle(model, pay, tex_map, box_map)
    staged_p = CDIR / "claymore.face_eye_rebuilt.k2d"
    write_bundle(staged_p, new_m, new_pay)
    new_sha = hashlib.sha256(staged_p.read_bytes()).hexdigest()[:10]
    print(f"Staged: {staged_p} (sha={new_sha}, bytes={staged_p.stat().st_size})")

    # Build enlarged A/B visual comparison sheet
    def on_bg(im, col=(24, 24, 30, 255)):
        bg = Image.new("RGBA", im.size, col)
        bg.alpha_composite(im)
        return bg.convert("RGB")

    fx, fy, fw, fh = fb_L["x"], fb_L["y"], fb_L["w"], fb_L["h"]
    hide = {"閉じ目R", "閉じ目L", "口P2L_0", "口P2L_1", "口P2L_2", "口P2L_3"}
    before_head = _composite_head(model, pay, hide).crop((fx - 10, fy - 10, fx + fw + 10, fy + fh + 10))
    after_head = _composite_head(new_m, new_pay, hide).crop((fx - 10, fy - 10, fx + fw + 10, fy + fh + 10))
    src_head = Image.fromarray(src_2k, "RGBA").crop((fx - 10, fy - 10, fx + fw + 10, fy + fh + 10))

    fb_b = Image.fromarray(old_fb, "RGBA")
    fb_a = Image.fromarray(new_fb, "RGBA")

    eb = (fx, fy + 62, fx + fw, fy + 132)
    eye_b = _composite_head(model, pay, hide).crop(eb)
    eye_a = _composite_head(new_m, new_pay, hide).crop(eb)
    eye_s = Image.fromarray(src_2k, "RGBA").crop(eb)

    cw = 380
    sheet = Image.new("RGB", (cw * 3 + 36, 440 + 400 + 320 + 60), (14, 14, 18))
    dr = ImageDraw.Draw(sheet)

    # Row 1: Full head composite (before / after / source)
    for i, (im, lbl, col) in enumerate([
        (before_head, "BEFORE: composite face", (255, 140, 140)),
        (after_head, "AFTER: composite face", (120, 255, 160)),
        (src_head, "SOURCE: rgba.png", (150, 210, 255)),
    ]):
        t = on_bg(im)
        t.thumbnail((cw - 12, 410), Image.Resampling.LANCZOS)
        sheet.paste(t, (12 + i * (cw + 6), 28))
        dr.text((12 + i * (cw + 6), 8), lbl, fill=col)

    # Row 2: Isolated face-base (before / after)
    y2 = 456
    for i, (im, lbl, col) in enumerate([
        (fb_b, "BEFORE: isolated face_base (hair/brows baked!)", (255, 140, 140)),
        (fb_a, "AFTER: isolated face_base (100% pure skin!)", (120, 255, 160)),
    ]):
        t = on_bg(im)
        t.thumbnail((cw - 12, 370), Image.Resampling.LANCZOS)
        sheet.paste(t, (12 + i * (cw + 6), y2 + 20))
        dr.text((12 + i * (cw + 6), y2), lbl, fill=col)

    # Row 3: 4x zoomed eyes (before / after / source)
    y3 = 860
    for i, (im, lbl, col) in enumerate([
        (eye_b, "BEFORE: eyes (4x)", (255, 140, 140)),
        (eye_a, "AFTER: eyes (4x)", (120, 255, 160)),
        (eye_s, "SOURCE: eyes (4x)", (150, 210, 255)),
    ]):
        t = on_bg(im).resize((cw - 12, int((cw - 12) * im.height / im.width)), Image.Resampling.LANCZOS)
        sheet.paste(t, (12 + i * (cw + 6), y3 + 20))
        dr.text((12 + i * (cw + 6), y3), lbl, fill=col)

    ab_p = CDIR / "claymore_face_eye_rebuild_ab.png"
    sheet.save(ab_p)
    print(f"A/B sheet: {ab_p}")

    if args.apply:
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = CDIR / f"claymore.k2d.pre_faceeyerebuild_{ts}"
        shutil.copy2(cur_p, bak)
        shutil.copy2(staged_p, cur_p)
        print(f"Backup: {bak}")
        print(f"Promoted: {cur_p} -> {new_sha}")
        ch = json.loads(STUDIO_JSON.read_text(encoding="utf-8"))
        ch.setdefault("rig", {})["sha256"] = new_sha
        ch.setdefault("history", []).append({
            "stage": "face_eye_rebuild",
            "when": ts,
            "sha256": new_sha,
            "prev_sha": "714f196247",
            "note": "Pure hair/brow-free face_base, real animated brows (shoulder armor baked onto torso), 4x narrower relaxed silver-lavender eyes matching source",
        })
        STUDIO_JSON.write_text(json.dumps(ch, indent=2, ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPTS / "register_stage_char.py"), "--k2d", str(cur_p), "--id", "claymore"], check=True)
        shutil.copy2(LAB / "forge-src" / "stage" / "claymore.k2d", LAB / "forge-src" / "pages_dist" / "stage" / "claymore.k2d")
        shutil.copy2(LAB / "forge-src" / "stage" / "manifest.json", LAB / "forge-src" / "pages_dist" / "stage" / "manifest.json")
        subprocess.run([sys.executable, str(SCRIPTS / "expression_guide.py"), "--id", "claymore", "--register"], check=True)
        subprocess.run([sys.executable, str(SCRIPTS / "production_sheets.py"), "--id", "claymore"], check=True)
        subprocess.run([sys.executable, str(SCRIPTS / "render_qa.py"), "--id", "claymore", "--k2d", str(cur_p), "--source", str(CDIR / "rgba.png"), "--json-out", str(CDIR / "render_qa_faceeyerebuild.json")], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
