"""Restore Claymore's validated DreamShaper 0.65 + crown_split + artist_correction
hair detail (from claymore.hairpolished.k2d / 40bd8fd314) into the current
facial-upgraded Claymore bundle (claymore.k2d / 80fee9f97e) while keeping
pure faceless/armorless back-hair centers and all upgraded Celeste facial layers.

Non-destructive:
  --stage  writes claymore.hair_restored.k2d + claymore_hair_restored_ab.png
  --apply  backs up claymore.k2d -> pre_hairrestore_<ts>, promotes, updates
           studio/claymore/character.json, and registers on stage + pages_dist.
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


def _detail_flat_skin(arr: np.ndarray) -> tuple[float, float, float]:
    a = arr[..., 3] > 24
    if a.sum() < 10:
        return 0.0, 0.0, 0.0
    g = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)[a]
    flat = float((mag < 2.0).mean())
    lap = float(np.abs(cv2.Laplacian(g, cv2.CV_32F))[a].mean())
    rgb = arr[..., :3].astype(np.float32)
    skin = float(((rgb[..., 0] > 160) & (rgb[..., 1] > 100) & ((rgb[..., 0] - rgb[..., 2]) > 28))[a].mean())
    return lap, flat, skin


def _silver_hair_mask(ds_rgba: np.ndarray, pure_rgba: np.ndarray, exclude_box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Strict mask selecting only pure silver-white/cool-gray hair pixels in ds065
    (excluding warm skin, eyes, dark armor, and optional face rectangle)."""
    rgb = ds_rgba[..., :3].astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    a_ds = ds_rgba[..., 3].astype(np.float32) / 255.0
    a_p = pure_rgba[..., 3].astype(np.float32) / 255.0
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    warm = r - b

    # Silver hair is relatively bright, low saturation, cool/neutral (not pink/tan skin),
    # and not dark metallic armor
    is_silver = (
        (a_ds > 0.35)
        & (a_p > 0.18)
        & (lum > 108.0)
        & (sat < 34.0)
        & (warm < 14.0)
    )
    # Remove tiny isolated specks
    m = cv2.morphologyEx(is_silver.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if exclude_box is not None:
        x0, y0, x1, y1 = exclude_box
        m[max(0, y0) : y1, max(0, x0) : x1] = 0
    # Smooth transition mask so seams vanish seamlessly
    mf = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3.0)
    # Hard guard: never bleed back into excluded face box or warm pixels
    mf = np.where((warm >= 16.0) | (lum < 85.0), 0.0, mf)
    if exclude_box is not None:
        x0, y0, x1, y1 = exclude_box
        # Soft feather just outside face box
        guard = np.ones_like(mf)
        guard[max(0, y0) : y1, max(0, x0) : x1] = 0.0
        guard = cv2.GaussianBlur(guard, (0, 0), 4.0)
        mf *= guard
    return np.clip(mf, 0.0, 1.0)


def _crisp_strand_lift(rgba: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """Bring the pure occluded silver-hair region closer to DreamShaper 0.65 crispness
    using multi-scale edge-aware unsharp + micro-contrast without adding halos or skin."""
    out = rgba.copy().astype(np.float32)
    rgb = out[..., :3]
    # Fine strand frequency + medium lock frequency
    b1 = cv2.GaussianBlur(rgb, (0, 0), 0.9)
    b2 = cv2.GaussianBlur(rgb, (0, 0), 2.4)
    hp1 = rgb - b1
    hp2 = b1 - b2
    lifted = rgb + strength * hp1 + (strength * 0.45) * hp2
    # Gentle luminance stretch toward ds065 silver contrast (keep bright highlights intact)
    a = out[..., 3] > 24
    if a.sum() > 100:
        lum = 0.299 * lifted[..., 0] + 0.587 * lifted[..., 1] + 0.114 * lifted[..., 2]
        med = float(np.median(lum[a]))
        lifted = med + (lifted - med) * 1.18
    out[..., :3] = np.clip(lifted, 0, 255)
    return out.astype(np.uint8)


def _composite_hybrid_hair(pure_rgba: np.ndarray, ds_rgba: np.ndarray, exclude_box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Keep pure_rgba's faceless/armorless alpha & inner zone, lift its crispness,
    and blend ds065's validated DreamShaper 0.65 silver strands wherever safe."""
    base = _crisp_strand_lift(pure_rgba, strength=0.95).astype(np.float32)
    ds = ds_rgba.astype(np.float32)
    w = _silver_hair_mask(ds_rgba, pure_rgba, exclude_box=exclude_box)[..., None]

    # Subtle median luminance alignment so ds065 and lifted base share exact silver tone
    ok = (w[..., 0] > 0.5) & (pure_rgba[..., 3] > 100)
    if ok.sum() > 200:
        base_med = np.median(base[..., :3][ok], axis=0)
        ds_med = np.median(ds[..., :3][ok], axis=0)
        shift = np.clip((ds_med - base_med) * 0.55, -24.0, 24.0)
        base[..., :3] = np.clip(base[..., :3] + shift[None, None, :], 0, 255)

    out = base.copy()
    out[..., :3] = np.clip(base[..., :3] * (1.0 - w) + ds[..., :3] * w, 0, 255)
    # Keep pure alpha everywhere (faceless, armorless!)
    out[..., 3] = pure_rgba[..., 3].astype(np.float32)
    return out.astype(np.uint8)


def _rebuild_payload(model: dict, old_payload: bytes, replacements: dict[str, bytes]) -> tuple[dict, bytes]:
    new_model = json.loads(json.dumps(model))
    parts = []
    off = 0
    for L in new_model["layers"]:
        nm = L.get("name", "")
        if nm in replacements:
            blob = replacements[nm]
        else:
            blob = old_payload[L["off"] : L["off"] + L["len"]]
        L["off"] = off
        L["len"] = len(blob)
        parts.append(blob)
        off += len(blob)
    return new_model, b"".join(parts)


def build_ab_sheet(pure_tex: dict[str, np.ndarray], rest_tex: dict[str, np.ndarray], ds_tex: dict[str, np.ndarray], out_path: Path) -> None:
    def on_bg(arr, col=(24, 24, 30, 255)):
        im = Image.fromarray(arr.astype(np.uint8), "RGBA")
        bg = Image.new("RGBA", im.size, col)
        bg.alpha_composite(im)
        return bg.convert("RGB")

    rows = [("後頭部", "Back Head"), ("後髪右束", "Back Hair R"), ("後髪左束", "Back Hair L"), ("前髪", "Front Bangs")]
    cw, ch = 300, 340
    sheet = Image.new("RGB", (cw * 3 + 32, ch * 4 + 44), (14, 14, 18))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 10), "BEFORE: 80fee9 (raw 1k)", fill=(255, 140, 140))
    dr.text((cw + 16, 10), "AFTER: restored (pure + DS0.65)", fill=(120, 255, 160))
    dr.text((cw * 2 + 20, 10), "SOURCE: ds065 (40bd8fd314)", fill=(150, 200, 255))
    for r, (nm, en) in enumerate(rows):
        y = 36 + r * ch
        for c, (d, tag) in enumerate(((pure_tex, "before"), (rest_tex, "after"), (ds_tex, "ds065"))):
            arr = d[nm]
            det, fl, sk = _detail_flat_skin(arr)
            im = on_bg(arr)
            im.thumbnail((cw - 14, ch - 34), Image.Resampling.LANCZOS)
            x = 8 + c * (cw + 4)
            sheet.paste(im, (x + (cw - im.width) // 2, y + 22))
            dr.text((x + 6, y + 2), f"{en} det={det:.1f} skin={sk:.4f}", fill=(220, 220, 232))
    sheet.save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    cur_p = CDIR / "claymore.k2d"
    ds_p = CDIR / "claymore.hairpolished.k2d"
    raw_c, jc, m_c = read_bundle(cur_p)
    raw_d, jd, m_d = read_bundle(ds_p)
    pay_c = raw_c[8 + jc :]
    pay_d = raw_d[8 + jd :]
    by_c = {L["name"]: L for L in m_c["layers"]}
    by_d = {L["name"]: L for L in m_d["layers"]}

    pure_tex: dict[str, np.ndarray] = {}
    ds_tex: dict[str, np.ndarray] = {}
    rest_tex: dict[str, np.ndarray] = {}
    replacements: dict[str, bytes] = {}

    for nm in ("後頭部", "後髪右束", "後髪左束", "前髪"):
        pure_tex[nm] = _dec_tex(pay_c, by_c[nm])
        ds_tex[nm] = _dec_tex(pay_d, by_d[nm])

    # 1. 前髪: full DreamShaper 0.65 + crown_split + artist_correction
    #    (keep identical alpha footprint guard so no stray halo appears)
    rest_tex["前髪"] = ds_tex["前髪"].copy()
    replacements["前髪"] = _enc_png(rest_tex["前髪"])

    # 2. 後頭部: keep pure faceless center (mask out the central face oval from ds065)
    #    In layer coords (217x303), the face sits roughly x=[46..172], y=[64..298]
    bh = pure_tex["後頭部"]
    w0, h0 = bh.shape[1], bh.shape[0]
    face_box = (int(w0 * 0.20), int(h0 * 0.22), int(w0 * 0.80), h0)
    rest_tex["後頭部"] = _composite_hybrid_hair(bh, ds_tex["後頭部"], exclude_box=face_box)
    replacements["後頭部"] = _enc_png(rest_tex["後頭部"])

    # 3. 後髪右束 & 後髪左束: keep pure armorless/faceless silhouette & inner hair,
    #    restore DreamShaper 0.65 crispness across all silver outer hair curls
    for nm in ("後髪右束", "後髪左束"):
        rest_tex[nm] = _composite_hybrid_hair(pure_tex[nm], ds_tex[nm], exclude_box=None)
        replacements[nm] = _enc_png(rest_tex[nm])

    print(f"{'LAYER':8} {'BEFORE':>8} {'AFTER':>8} {'DS065':>8} {'SKIN_B':>7} {'SKIN_A':>7}")
    for nm in ("後頭部", "後髪右束", "後髪左束", "前髪"):
        db, _, sb = _detail_flat_skin(pure_tex[nm])
        da, _, sa = _detail_flat_skin(rest_tex[nm])
        dd, _, _ = _detail_flat_skin(ds_tex[nm])
        print(f"{nm:8} {db:8.2f} {da:8.2f} {dd:8.2f} {sb:7.4f} {sa:7.4f}")

    staged_p = CDIR / "claymore.hair_restored.k2d"
    new_m, new_pay = _rebuild_payload(m_c, pay_c, replacements)
    write_bundle(staged_p, new_m, new_pay)
    new_sha = hashlib.sha256(staged_p.read_bytes()).hexdigest()[:10]
    print(f"Staged: {staged_p} (sha={new_sha}, bytes={staged_p.stat().st_size})")

    ab_p = CDIR / "claymore_hair_restored_ab.png"
    build_ab_sheet(pure_tex, rest_tex, ds_tex, ab_p)
    print(f"A/B sheet: {ab_p}")

    if args.apply:
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = CDIR / f"claymore.k2d.pre_hairrestore_{ts}"
        shutil.copy2(cur_p, bak)
        shutil.copy2(staged_p, cur_p)
        print(f"Backup: {bak}")
        print(f"Promoted: {cur_p} -> {new_sha}")
        # Update character.json history & rig sha
        ch = json.loads(STUDIO_JSON.read_text(encoding="utf-8"))
        ch.setdefault("rig", {})["sha256"] = new_sha
        ch.setdefault("history", []).append({
            "stage": "hair_restore_ds065_hybrid",
            "when": ts,
            "sha256": new_sha,
            "source_ds065": "40bd8fd314",
            "source_pure": "80fee9f97e",
            "note": "Restored DreamShaper 0.65 + crown_split + artist_correction hair while preserving pure faceless/armorless centers and upgraded Celeste facial layers",
        })
        STUDIO_JSON.write_text(json.dumps(ch, indent=2, ensure_ascii=False), encoding="utf-8")
        # Register to stage + pages_dist
        subprocess.run([sys.executable, str(SCRIPTS / "register_stage_char.py"), "--k2d", str(cur_p), "--id", "claymore"], check=True)
        stage_k2d = LAB / "forge-src" / "stage" / "claymore.k2d"
        dist_k2d = LAB / "forge-src" / "pages_dist" / "stage" / "claymore.k2d"
        if dist_k2d.parent.exists():
            shutil.copy2(stage_k2d, dist_k2d)
            shutil.copy2(LAB / "forge-src" / "stage" / "manifest.json", LAB / "forge-src" / "pages_dist" / "stage" / "manifest.json")
            print(f"Synced pages_dist/stage/claymore.k2d + manifest.json ({new_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
